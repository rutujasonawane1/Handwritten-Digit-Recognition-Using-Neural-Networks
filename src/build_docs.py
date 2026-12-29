"""Generate Abstract, Synopsis, Project Report (.docx), and Presentation (.pptx) from real metrics."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxRGB
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PptxInches
from pptx.util import Pt as PptxPt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DOCS_DIR = PROJECT_ROOT / "docs"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"


def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def add_styled_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)


def add_image_if_exists(doc: Document, filename: str, width_in: float, caption: str) -> None:
    path = OUTPUTS_DIR / filename
    if path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Inches(width_in))
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.runs[0].italic = True
        cap.runs[0].font.size = Pt(9.5)
        cap.runs[0].font.color.rgb = RGBColor(0x55, 0x55, 0x55)


def build_abstract(m: dict) -> None:
    doc = Document()
    title = doc.add_heading("ABSTRACT", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph("Handwritten Digit Recognition Using Neural Networks (MNIST Dataset)")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.runs[0].bold = True
    sub.runs[0].font.size = Pt(13)

    mlp_acc = m["mlp"]["test_accuracy"] * 100
    cnn_acc = m["cnn"]["test_accuracy"] * 100
    cnn_err = m["cnn"]["errors"]
    sample_pred = m.get("sample_prediction") or {}
    sample_conf = sample_pred.get("confidence", 0.0) * 100

    doc.add_paragraph(
        "Handwritten digit recognition is a foundational task in computer vision and optical "
        "character recognition (OCR), with wide-ranging applications in automated bank cheque "
        "processing, postal code sorting, digitized form entry, and educational tools. Despite "
        "its conceptual simplicity, recognizing handwritten digits accurately is challenging due "
        "to wide variations in stroke thickness, slant, centering, and individual writing styles."
    )
    doc.add_paragraph(
        "This project designs, trains, evaluates, and deploys neural network classifiers on the "
        "benchmark MNIST Handwritten Digits Dataset, comprising 70,000 grayscale images of digits "
        "0 through 9 (60,000 training images and 10,000 testing images, each 28 × 28 pixels). "
        "Following pixel normalization to [0, 1] and exploratory class-balance analysis using Pandas, "
        "two architectures are implemented in TensorFlow/Keras with Softmax output layers and "
        "EarlyStopping regularization: a Multi-Layer Perceptron (MLP) and a Convolutional Neural "
        "Network (CNN)."
    )
    doc.add_paragraph(
        f"On the unseen 10,000-image test set, the MLP achieved {mlp_acc:.2f}% accuracy "
        f"({m['mlp']['errors']} errors), while the CNN achieved {cnn_acc:.2f}% accuracy "
        f"({cnn_err} errors, test loss {m['cnn']['test_loss']:.4f}), comfortably exceeding the "
        f"95% target outcome. Evaluated on an external handwritten digit sample (3-digit.PNG) "
        f"after MNIST-style bounding-box centering and grayscale normalization, the deployed CNN "
        f"correctly predicted digit {sample_pred.get('predicted_digit', 3)} with "
        f"{sample_conf:.2f}% confidence. The complete system is packaged with modular Python "
        "scripts, a locally runnable Jupyter Notebook, and an interactive Streamlit web application "
        "for real-time digit classification."
    )

    kw = doc.add_paragraph()
    r = kw.add_run("Keywords: ")
    r.bold = True
    kw.add_run("MNIST, Handwritten Digit Recognition, Neural Networks, MLP, CNN, TensorFlow, Keras, Softmax, Image Classification, Streamlit.")

    out = DOCS_DIR / "Abstract.docx"
    doc.save(out)
    print(f"Saved {out}")


def build_synopsis(m: dict) -> None:
    doc = Document()
    title = doc.add_heading("PROJECT SYNOPSIS", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph("Handwritten Digit Recognition Using Neural Networks (MNIST Dataset)")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.runs[0].bold = True
    sub.runs[0].font.size = Pt(13)

    add_styled_heading(doc, "1. Introduction", level=1)
    doc.add_paragraph(
        "Automatic recognition of handwritten digits is a core problem in artificial intelligence "
        "and deep learning. This project demonstrates how neural networks learn visual patterns "
        "directly from raw pixel data to classify handwritten digits (0–9) with high accuracy."
    )

    add_styled_heading(doc, "2. Problem Statement", level=1)
    doc.add_paragraph(
        "Manual entry of handwritten numerical fields on bank cheques, postal envelopes, and "
        "paper forms is slow and error-prone. There is a need for an accurate, automated, and "
        "easy-to-deploy deep learning system capable of identifying handwritten digits regardless "
        "of writing style."
    )

    add_styled_heading(doc, "3. Objectives", level=1)
    for item in [
        "Understand the fundamentals of artificial and convolutional neural networks.",
        "Preprocess and explore the MNIST dataset (normalization, reshaping, class distribution).",
        "Design, train, and compare MLP and CNN architectures using TensorFlow and Keras.",
        "Evaluate performance using accuracy, loss curves, classification reports, and confusion matrices.",
        "Deploy an interactive digit recognition web application using Streamlit.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    add_styled_heading(doc, "4. Dataset & Software Requirements", level=1)
    table = doc.add_table(rows=6, cols=2)
    table.style = "Light Grid Accent 1"
    rows = [
        ("Dataset", "MNIST Handwritten Digits (70,000 images, 28×28 grayscale, classes 0–9)"),
        ("Split", "60,000 Training (10% validation split) / 10,000 Unseen Testing"),
        ("Language", "Python 3.12"),
        ("Core Libraries", "TensorFlow/Keras, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, OpenCV, Pillow"),
        ("Deployment", "Streamlit Web App & Command-Line Inference Script"),
        ("Environment", "VS Code, Jupyter Notebook / Google Colab"),
    ]
    for i, (k, v) in enumerate(rows):
        table.cell(i, 0).text = k
        table.cell(i, 0).paragraphs[0].runs[0].bold = True
        table.cell(i, 1).text = v

    add_styled_heading(doc, "5. Methodology / Project Workflow", level=1)
    for phase in [
        "Phase 1 — Data Collection: Load MNIST via keras.datasets.mnist and inspect shapes and samples.",
        "Phase 2 — Data Preprocessing: Normalize pixels from [0, 255] to [0, 1]; apply channel dimension expansion for CNN.",
        "Phase 3 — Model Development: Build MLP (Dense 128-64-10 Softmax) and CNN (Conv32-Pool-Conv64-Pool-Dense128-10 Softmax).",
        "Phase 4 — Model Training: Train with Adam optimizer, Sparse Categorical Crossentropy, validation split, and EarlyStopping.",
        "Phase 5 — Testing & Evaluation: Measure test accuracy/loss, precision/recall/F1, confusion matrix, and misclassified cases.",
        "Phase 6 — Prediction & Deployment: Predict custom images (e.g., 3-digit.PNG) via CLI and Streamlit app.",
    ]:
        doc.add_paragraph(phase, style="List Bullet")

    add_styled_heading(doc, "6. Expected & Achieved Outcomes", level=1)
    doc.add_paragraph(
        f"Expected accuracy above 95%. Achieved test accuracy: "
        f"MLP = {m['mlp']['test_accuracy'] * 100:.2f}%, "
        f"CNN = {m['cnn']['test_accuracy'] * 100:.2f}%."
    )

    add_styled_heading(doc, "7. Applications", level=1)
    for app in [
        "Bank cheque amount recognition",
        "Postal ZIP/PIN code sorting",
        "Optical Character Recognition (OCR) engines",
        "Automated survey and exam form processing",
        "Interactive educational AI demonstrations",
    ]:
        doc.add_paragraph(app, style="List Bullet")

    out = DOCS_DIR / "Synopsis.docx"
    doc.save(out)
    print(f"Saved {out}")


def build_report(m: dict) -> None:
    doc = Document()

    # Cover Page
    for _ in range(4):
        doc.add_paragraph("")
    t = doc.add_heading("Handwritten Digit Recognition\nUsing Neural Networks", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s = doc.add_paragraph("MNIST Dataset — Comparative Study of MLP and CNN Architectures")
    s.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s.runs[0].font.size = Pt(14)
    s.runs[0].font.color.rgb = RGBColor(0x44, 0x44, 0x44)
    for _ in range(6):
        doc.add_paragraph("")
    meta = doc.add_paragraph("PROJECT REPORT\nArtificial Intelligence & Machine Learning\nPython | TensorFlow | Keras | Scikit-learn | Streamlit")
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.runs[0].bold = True
    doc.add_page_break()

    # 1. Abstract & Overview
    add_styled_heading(doc, "1. Project Overview & Objectives", level=1)
    doc.add_paragraph(
        "The MNIST Digit Classification project builds an end-to-end deep learning system capable "
        "of recognizing handwritten digits from 0 to 9. By comparing a Multi-Layer Perceptron (MLP) "
        "against a Convolutional Neural Network (CNN), the project illustrates the advantage of "
        "spatial feature extraction in image classification."
    )
    for obj in [
        "Understand neural network layers, activations (ReLU, Softmax), loss functions, and backpropagation.",
        "Preprocess image data with normalization and MNIST-style centering for external inputs.",
        "Train, monitor, and regularize deep learning models using validation curves and EarlyStopping.",
        "Evaluate models rigorously using Scikit-learn classification reports and confusion matrices.",
        "Deploy a real-time interactive prediction tool via Streamlit and CLI.",
    ]:
        doc.add_paragraph(obj, style="List Bullet")

    # 2. Dataset
    add_styled_heading(doc, "2. Dataset Description & Exploration", level=1)
    doc.add_paragraph(
        "The MNIST (Modified National Institute of Standards and Technology) dataset contains "
        "70,000 grayscale images of handwritten digits (28 × 28 pixels each, values 0–255). "
        "It is split into 60,000 training images and 10,000 testing images across 10 balanced classes (0–9)."
    )
    add_image_if_exists(doc, "sample_digits.png", 4.6, "Figure 1: Sample 28×28 grayscale handwritten digits from the MNIST training set.")
    add_image_if_exists(doc, "class_distribution.png", 5.8, "Figure 2: Class distribution across the 60,000 training and 10,000 testing images.")

    # 3. Preprocessing
    add_styled_heading(doc, "3. Data Preprocessing", level=1)
    for step in [
        "Normalization: Pixel values are cast to float32 and divided by 255.0 so inputs lie in [0.0, 1.0].",
        "Reshaping: MLP accepts (N, 28, 28) flattened to 784 features; CNN accepts (N, 28, 28, 1) with an explicit grayscale channel.",
        "External Image Pipeline (src/preprocess.py): Uses proper OpenCV COLOR_BGR2GRAY conversion, border-based auto-inversion for black-ink-on-white-paper photos, thresholding, bounding-box cropping, aspect-preserving resize to 20×20, and centering inside a 28×28 canvas.",
    ]:
        doc.add_paragraph(step, style="List Bullet")

    # 4. Model Architecture
    add_styled_heading(doc, "4. Model Architectures & Key Fixes", level=1)
    doc.add_paragraph(
        "The baseline notebook originally used a sigmoid output layer with sparse categorical "
        "crossentropy (resulting in unnormalized probabilities summing above 1.0). Both improved "
        "models below use Softmax output activation, keras.Input() declarations, Dropout regularization, "
        "and EarlyStopping (patience = 3 on validation loss)."
    )
    arch_table = doc.add_table(rows=3, cols=4)
    arch_table.style = "Light Grid Accent 1"
    headers = ["Model", "Architecture", "Parameters", "Optimizer / Loss"]
    for j, h in enumerate(headers):
        arch_table.cell(0, j).text = h
        arch_table.cell(0, j).paragraphs[0].runs[0].bold = True
    arch_table.cell(1, 0).text = "MLP (Dense NN)"
    arch_table.cell(1, 1).text = "Input(28,28) → Flatten → Dense(128, ReLU) → Dropout(0.2) → Dense(64, ReLU) → Dense(10, Softmax)"
    arch_table.cell(1, 2).text = f"{m['mlp']['params']:,}"
    arch_table.cell(1, 3).text = "Adam / Sparse Categorical Crossentropy"
    arch_table.cell(2, 0).text = "CNN (Conv NN)"
    arch_table.cell(2, 1).text = "Input(28,28,1) → Conv2D(32,3×3) → MaxPool → Conv2D(64,3×3) → MaxPool → Flatten → Dense(128, ReLU) → Dropout(0.3) → Dense(10, Softmax)"
    arch_table.cell(2, 2).text = f"{m['cnn']['params']:,}"
    arch_table.cell(2, 3).text = "Adam / Sparse Categorical Crossentropy"

    # 5. Training & Results
    add_styled_heading(doc, "5. Training Results & Model Comparison", level=1)
    res_table = doc.add_table(rows=3, cols=6)
    res_table.style = "Light Grid Accent 1"
    r_headers = ["Model", "Epochs", "Train Time", "Test Accuracy", "Test Loss", "Errors / 10,000"]
    for j, h in enumerate(r_headers):
        res_table.cell(0, j).text = h
        res_table.cell(0, j).paragraphs[0].runs[0].bold = True
    for i, key in enumerate(["mlp", "cnn"], start=1):
        res_table.cell(i, 0).text = m[key]["name"]
        res_table.cell(i, 1).text = str(m[key]["epochs_trained"])
        res_table.cell(i, 2).text = f"{m[key]['train_time_sec']:.1f} s"
        res_table.cell(i, 3).text = f"{m[key]['test_accuracy'] * 100:.2f}%"
        res_table.cell(i, 4).text = f"{m[key]['test_loss']:.4f}"
        res_table.cell(i, 5).text = str(m[key]["errors"])

    add_image_if_exists(doc, "training_curves_mlp.png", 6.0, "Figure 3: MLP training vs. validation accuracy and loss curves.")
    add_image_if_exists(doc, "training_curves_cnn.png", 6.0, "Figure 4: CNN training vs. validation accuracy and loss curves.")
    add_image_if_exists(doc, "model_comparison.png", 5.8, "Figure 5: Test accuracy and loss comparison between MLP and CNN.")

    # 6. Evaluation & Error Analysis
    add_styled_heading(doc, "6. Evaluation & Error Analysis (Best Model: CNN)", level=1)
    add_image_if_exists(doc, "confusion_matrix.png", 5.3, "Figure 6: Confusion matrix for the best model on the 10,000-image test set.")

    # Per-class report table
    rep = m[m["best_model"].lower()]["classification_report"]
    ct = doc.add_table(rows=11, cols=5)
    ct.style = "Light Grid Accent 1"
    for j, h in enumerate(["Digit", "Precision", "Recall", "F1-Score", "Support"]):
        ct.cell(0, j).text = h
        ct.cell(0, j).paragraphs[0].runs[0].bold = True
    for d in range(10):
        row = rep[str(d)]
        ct.cell(d + 1, 0).text = str(d)
        ct.cell(d + 1, 1).text = f"{row['precision']:.4f}"
        ct.cell(d + 1, 2).text = f"{row['recall']:.4f}"
        ct.cell(d + 1, 3).text = f"{row['f1-score']:.4f}"
        ct.cell(d + 1, 4).text = str(int(row["support"]))

    add_image_if_exists(doc, "misclassified_samples.png", 5.8, "Figure 7: Representative misclassified digits showing ambiguous handwriting.")

    # 7. External Prediction & Deployment
    add_styled_heading(doc, "7. Prediction Output & Deployment", level=1)
    sp = m.get("sample_prediction") or {}
    doc.add_paragraph(
        f"The deployed {m['best_model']} model was tested on the external sample image "
        f"'{sp.get('image', '3-digit.PNG')}'. After preprocessing, the model predicted digit "
        f"{sp.get('predicted_digit', 3)} with {sp.get('confidence', 0.0) * 100:.2f}% confidence "
        f"(Softmax probability sum = {sp.get('probabilities_sum', 1.0):.4f})."
    )
    add_image_if_exists(doc, "prediction_3-digit.png", 6.1, "Figure 8: External image prediction pipeline on 3-digit.PNG.")
    doc.add_paragraph(
        "The project includes both a CLI prediction script (src/predict.py) and an interactive "
        "Streamlit web application (app.py) allowing users to upload images, test the sample image, "
        "or inspect random MNIST test digits with live confidence charts."
    )

    # 8. Conclusion & Future Scope
    add_styled_heading(doc, "8. Applications, Conclusion & Future Scope", level=1)
    doc.add_paragraph(
        "Real-world applications include bank cheque processing, postal code recognition, OCR pipelines, "
        "educational learning tools, and automated form digitization. Both neural network architectures "
        f"surpassed the 95% accuracy goal, with the CNN achieving {m['cnn']['test_accuracy'] * 100:.2f}% "
        "test accuracy. Future enhancements include data augmentation (rotation/shift), multi-digit "
        "segmentation for full postal codes or amounts, and mobile/TFLite deployment."
    )

    out = DOCS_DIR / "Project_Report.docx"
    doc.save(out)
    print(f"Saved {out}")


def add_slide_title(slide, title_text: str, subtitle_text: str | None = None) -> None:
    box = slide.shapes.add_textbox(PptxInches(0.6), PptxInches(0.35), PptxInches(12.1), PptxInches(0.75))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.size = PptxPt(28)
    p.font.bold = True
    p.font.color.rgb = PptxRGB(0x1B, 0x36, 0x5D)
    if subtitle_text:
        sub_box = slide.shapes.add_textbox(PptxInches(0.6), PptxInches(1.0), PptxInches(12.1), PptxInches(0.4))
        sp = sub_box.text_frame.paragraphs[0]
        sp.text = subtitle_text
        sp.font.size = PptxPt(14)
        sp.font.color.rgb = PptxRGB(0x55, 0x66, 0x77)


def add_bullets(slide, items: list[str], left=0.7, top=1.6, width=11.8, height=5.0, font_size=18) -> None:
    box = slide.shapes.add_textbox(PptxInches(left), PptxInches(top), PptxInches(width), PptxInches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, text in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {text}"
        p.font.size = PptxPt(font_size)
        p.font.color.rgb = PptxRGB(0x22, 0x22, 0x22)
        p.space_after = PptxPt(12)


def add_pic(slide, filename: str, left: float, top: float, width: float | None = None, height: float | None = None) -> None:
    path = OUTPUTS_DIR / filename
    if path.exists():
        kwargs = {}
        if width is not None:
            kwargs["width"] = PptxInches(width)
        if height is not None:
            kwargs["height"] = PptxInches(height)
        slide.shapes.add_picture(str(path), PptxInches(left), PptxInches(top), **kwargs)


def build_presentation(m: dict) -> None:
    prs = Presentation()
    prs.slide_width = PptxInches(13.333)
    prs.slide_height = PptxInches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title Slide
    s1 = prs.slides.add_slide(blank)
    bg = s1.background.fill
    bg.solid()
    bg.fore_color.rgb = PptxRGB(0x1B, 0x36, 0x5D)
    tb = s1.shapes.add_textbox(PptxInches(1.0), PptxInches(2.1), PptxInches(11.3), PptxInches(3.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.text = "Handwritten Digit Recognition\nUsing Neural Networks"
    p1.font.size = PptxPt(44)
    p1.font.bold = True
    p1.font.color.rgb = PptxRGB(0xFF, 0xFF, 0xFF)
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = PptxPt(24)
    p2.text = "MNIST Dataset  |  MLP & CNN Comparison  |  TensorFlow & Keras"
    p2.font.size = PptxPt(20)
    p2.font.color.rgb = PptxRGB(0xCB, 0xDC, 0xF0)

    # Slide 2: Overview & Objectives
    s2 = prs.slides.add_slide(blank)
    add_slide_title(s2, "Project Overview & Objectives")
    add_bullets(s2, [
        "Build an intelligent system to classify handwritten digits (0–9) from grayscale images.",
        "Dataset: MNIST (70,000 images — 60,000 training, 10,000 testing, 28×28 pixels).",
        "Understand neural networks, image preprocessing, training curves, and evaluation metrics.",
        "Compare a Multi-Layer Perceptron (MLP) against a Convolutional Neural Network (CNN).",
        "Achieve well over 95% test accuracy and deploy an interactive Streamlit web app.",
    ])

    # Slide 3: Dataset Exploration
    s3 = prs.slides.add_slide(blank)
    add_slide_title(s3, "Dataset Exploration: Sample Digits & Class Balance")
    add_pic(s3, "sample_digits.png", 0.6, 1.4, width=5.5)
    add_pic(s3, "class_distribution.png", 6.3, 1.9, width=6.5)

    # Slide 4: Preprocessing & Workflow
    s4 = prs.slides.add_slide(blank)
    add_slide_title(s4, "Project Workflow & Data Preprocessing")
    add_bullets(s4, [
        "Phase 1 — Data Collection: Load MNIST from keras.datasets.mnist.",
        "Phase 2 — Preprocessing: Normalize pixels [0, 255] → [0.0, 1.0] (float32); add channel dim for CNN.",
        "Phase 3 — Model Design: ReLU hidden layers, Dropout regularization, Softmax output (probabilities sum to 1.0).",
        "Phase 4 — Training: Adam optimizer, Sparse Categorical Crossentropy, 10% validation split, EarlyStopping.",
        "Phase 5 — Evaluation: Classification report, confusion matrix, and misclassified sample analysis.",
        "Phase 6 — Prediction: CLI tool (src/predict.py) and interactive Streamlit app (app.py).",
    ], font_size=17)

    # Slide 5: Model Architectures
    s5 = prs.slides.add_slide(blank)
    add_slide_title(s5, "Neural Network Architectures (MLP vs. CNN)")
    add_bullets(s5, [
        f"MLP (Dense NN) — {m['mlp']['params']:,} parameters:",
        "    Input(28×28) → Flatten(784) → Dense(128, ReLU) → Dropout(0.2) → Dense(64, ReLU) → Dense(10, Softmax)",
        f"CNN (Convolutional NN) — {m['cnn']['params']:,} parameters:",
        "    Input(28×28×1) → Conv2D(32, 3×3) → MaxPool(2×2) → Conv2D(64, 3×3) → MaxPool(2×2)",
        "    → Flatten → Dense(128, ReLU) → Dropout(0.3) → Dense(10, Softmax)",
        "Why Softmax? Produces a valid probability distribution over classes 0–9 (fixes original sigmoid bug).",
    ], font_size=17)

    # Slide 6: Training Curves (MLP)
    s6 = prs.slides.add_slide(blank)
    add_slide_title(s6, "MLP Training & Validation Curves", f"Test Accuracy: {m['mlp']['test_accuracy']*100:.2f}% | Test Loss: {m['mlp']['test_loss']:.4f}")
    add_pic(s6, "training_curves_mlp.png", 0.7, 1.65, width=11.9)

    # Slide 7: Training Curves (CNN)
    s7 = prs.slides.add_slide(blank)
    add_slide_title(s7, "CNN Training & Validation Curves", f"Test Accuracy: {m['cnn']['test_accuracy']*100:.2f}% | Test Loss: {m['cnn']['test_loss']:.4f}")
    add_pic(s7, "training_curves_cnn.png", 0.7, 1.65, width=11.9)

    # Slide 8: Model Comparison
    s8 = prs.slides.add_slide(blank)
    add_slide_title(s8, "Model Comparison on 10,000 Unseen Test Images")
    add_pic(s8, "model_comparison.png", 0.9, 1.55, width=11.5)

    # Slide 9: Confusion Matrix
    s9 = prs.slides.add_slide(blank)
    add_slide_title(s9, f"Confusion Matrix — Best Model ({m['best_model']})", f"Only {m[m['best_model'].lower()]['errors']} misclassifications out of 10,000 test images")
    add_pic(s9, "confusion_matrix.png", 2.9, 1.4, height=5.8)

    # Slide 10: Error Analysis
    s10 = prs.slides.add_slide(blank)
    add_slide_title(s10, "Error Analysis: Sample Misclassified Digits")
    add_pic(s10, "misclassified_samples.png", 1.1, 1.45, width=11.1)

    # Slide 11: External Prediction Demo
    sp = m.get("sample_prediction") or {}
    s11 = prs.slides.add_slide(blank)
    add_slide_title(
        s11,
        "Prediction Output on External Image (3-digit.PNG)",
        f"Predicted: {sp.get('predicted_digit', 3)}  |  Confidence: {sp.get('confidence', 0)*100:.2f}%  |  Softmax Sum: {sp.get('probabilities_sum', 1):.4f}",
    )
    add_pic(s11, "prediction_3-digit.png", 0.65, 1.8, width=12.0)

    # Slide 12: Applications & Conclusion
    s12 = prs.slides.add_slide(blank)
    add_slide_title(s12, "Applications, Conclusion & Future Scope")
    add_bullets(s12, [
        "Applications: Bank cheque reading, postal code sorting, OCR engines, form digitization, education.",
        f"Outcome Achieved: MLP ({m['mlp']['test_accuracy']*100:.2f}%) and CNN ({m['cnn']['test_accuracy']*100:.2f}%) both exceed the 95% target.",
        "Deliverables Complete: Modular .py scripts, refactored .ipynb, Streamlit app, Word docs, PPT & screenshots.",
        "Future Scope: Data augmentation, multi-digit segmentation, TensorFlow Lite mobile deployment.",
    ], font_size=18)

    out = DOCS_DIR / "MNIST_Presentation.pptx"
    prs.save(out)
    print(f"Saved {out}")


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    m = load_metrics()
    build_abstract(m)
    build_synopsis(m)
    build_report(m)
    build_presentation(m)


if __name__ == "__main__":
    main()
