# SortBot AI ♻️

## Intelligent Waste Classification and Sorting System

SortBot AI is a machine learning-based application that identifies waste materials from uploaded images and recommends the appropriate recycling bin.

The application uses **MobileNetV2 with Transfer Learning** to classify waste into four categories: Cardboard, Glass, Metal, and Plastic.

The project demonstrates the practical application of image classification and transfer learning as part of an undergraduate Computer Science Machine Learning semester project.

---

## 1. Project Information

| Detail | Information |
|---|---|
| Project Name | SortBot AI |
| Description | Intelligent Waste Classification and Sorting System |
| Academic Level | BS Computer Science Semester Project |
| University | Federal Urdu University of Arts, Science & Technology (FUUAST), Islamabad |
| Department | Computer Science |
| Course | Machine Learning |
| Delivered to | Dr. Fakhra Kashif |
| Developer | Shujaat Karim |
| Primary Model | MobileNetV2 |

---

## 2. Project Objectives

The main objectives of SortBot AI are:

- Develop an image-based waste classification application.
- Apply Transfer Learning using MobileNetV2.
- Classify waste images into four predefined categories.
- Display prediction confidence.
- Recommend the appropriate recycling bin.
- Demonstrate the practical use of machine learning in waste management.

---

## 3. Main Features

- **Image Upload:** Upload an image of waste from your device.
- **Image Preview:** View the uploaded image before classification.
- **Waste Classification:** Predict the waste category using the trained model.
- **Confidence Score:** Display the prediction confidence as a percentage.
- **Recycling Recommendation:** Recommend the appropriate recycling bin.
- **Image Replacement:** Upload another image and perform a new prediction.

---

## 4. Supported Waste Categories

The application supports exactly four waste categories:

| No. | Category | Recommended Bin |
|---|---|---|
| 1 | Cardboard | Cardboard Recycling Bin |
| 2 | Glass | Glass Recycling Bin |
| 3 | Metal | Metal Recycling Bin |
| 4 | Plastic | Plastic Recycling Bin |

Recycling acceptance may vary depending on local recycling facilities.

---

## 5. Machine Learning Model

### MobileNetV2 with Transfer Learning

SortBot AI uses MobileNetV2, a pretrained convolutional neural network originally trained on ImageNet.

Instead of training an entire model from scratch, Transfer Learning is used to adapt the pretrained model for the four selected waste categories.

**Model configuration:**

- Architecture: MobileNetV2
- Pretrained weights: ImageNet
- Learning approach: Transfer Learning
- Initial base model: Frozen
- Classification output: Four classes
- Input image size: 224 × 224 pixels
- Image format: RGB
- Framework: TensorFlow/Keras
- Dataset: TrashNet

### Dataset

The TrashNet dataset is used for training and evaluation.

Only the following categories are included:

- Cardboard
- Glass
- Metal
- Plastic

The dataset is prepared and used through a Kaggle Notebook.

---

## 6. Model Evaluation

The trained MobileNetV2 model was evaluated on the stratified 4-class TrashNet dataset (`train`: 1,256 images, `validation`: 268 images, `test`: 272 images):

- **Training Accuracy (Epoch 15):** 92.83% (Loss: 0.2076)
- **Validation Accuracy (Epoch 15):** 91.04% (Loss: 0.2915)
- **Test Accuracy (272 images):** 85.29% (Loss: 0.3861)

### Per-Class Test Set Metrics

| Category | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Cardboard | 1.0000 | 0.9672 | 0.9833 | 61 |
| Glass | 0.7468 | 0.7763 | 0.7613 | 76 |
| Metal | 0.8382 | 0.9194 | 0.8769 | 62 |
| Plastic | 0.8636 | 0.7808 | 0.8201 | 73 |
| **Macro Avg** | **0.8622** | **0.8609** | **0.8604** | **272** |
| **Weighted Avg** | **0.8558** | **0.8529** | **0.8532** | **272** |

### Test Set Confusion Matrix

Rows = True class, Columns = Predicted class (`cardboard`, `glass`, `metal`, `plastic`):

```text
[[59,  1,  0,  1],
 [ 0, 59, 10,  7],
 [ 0,  4, 57,  1],
 [ 0, 15,  1, 57]]
```

### Presentation Graphs (`results/`)

High-resolution (300 DPI) graphs generated from the actual dataset and evaluation results are saved in `results/` for academic presentation:

- `results/before_after_cleaning.png` — Before vs. after data cleaning (6 original TrashNet classes vs. 4 selected classes).
- `results/before_after_preprocessing.png` — Before vs. after image preprocessing (raw image → 224×224 RGB → MobileNetV2 `[-1, 1]` input).
- `results/dataset_distribution.png` — Image counts per category across Train, Validation, and Test splits.
- `results/training_curves.png` — Training and validation accuracy & loss over 15 epochs.
- `results/confusion_matrix.png` — Test set confusion matrix (272 images, 85.29% accuracy).
- `results/per_class_metrics.png` — Per-class Precision, Recall, and F1-Score comparison.

---

## 7. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow/Keras | Model development and training |
| MobileNetV2 | Image classification |
| Streamlit | Web application interface |
| NumPy | Numerical operations |
| Pillow | Image handling |
| scikit-learn | Model evaluation |
| Kaggle Notebooks | Model training environment |

---

## 8. Project Folder Structure

```text
SortBot-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── rules.md
│
├── dataset/
│   └── README.md
│
├── models/
│   └── sortbot_model.keras
│
├── config/
│   └── class_names.json
│
├── notebooks/
│   └── SortBot_AI_Training.ipynb
│
├── utils/
│   ├── preprocessing.py
│   └── prediction.py
│
├── results/
│   ├── before_after_cleaning.png
│   ├── before_after_preprocessing.png
│   ├── dataset_distribution.png
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── per_class_metrics.png
│
└── assets/
    └── fuuast_logo.png
```

### Folder Description

| Folder/File | Purpose |
|---|---|
| `app.py` | Main Streamlit application |
| `requirements.txt` | Required Python libraries |
| `README.md` | Project documentation |
| `rules.md` | Development instructions |
| `dataset/` | Dataset preparation instructions |
| `models/` | Stores the trained ML model |
| `config/` | Stores class names and configuration |
| `notebooks/` | Contains the Kaggle training notebook |
| `utils/` | Contains image preprocessing and prediction code |
| `results/` | Contains presentation-ready evaluation and dataset graphs |
| `assets/` | Contains the official FUUAST logo |

The actual dataset does not need to be copied into the project if it remains available in Kaggle during training.

---

## 9. Installation and Setup

### Step 1: Open the Project Folder

Download or copy the SortBot-AI project to your computer.

### Step 2: Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the Trained Model

Make sure the trained model and class mapping are available:

```text
models/sortbot_model.keras
config/class_names.json
```

The model is trained separately using the Kaggle Notebook.

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your web browser.

---

## 10. Dataset Preparation

The TrashNet dataset should be downloaded and prepared in the Kaggle Notebook.

Only four categories should be selected:

- Cardboard
- Glass
- Metal
- Plastic

Prepare the training and validation data consistently.

For dataset instructions, see:

`dataset/README.md`

---

## 11. Prediction Confidence

The application displays the model's prediction confidence as a percentage.

If the confidence is below 60%, the application should display a warning indicating that the prediction is uncertain and should be checked manually.

A confidence score does not guarantee that a prediction is correct.

---

## 12. Project Limitations

- The application supports only four waste categories.
- Prediction quality depends on the training dataset and uploaded image.
- Poor lighting, image quality, and unusual objects may affect predictions.
- Confidence scores do not guarantee correctness.
- The application classifies images but does not physically sort waste.
- Recycling recommendations do not replace local recycling guidelines.

---

## 13. Academic Purpose

SortBot AI demonstrates the practical implementation of:

- Image classification
- Convolutional Neural Networks
- Transfer Learning
- MobileNetV2
- Dataset preparation
- Image preprocessing
- Model training and evaluation
- Machine learning application development

This project is developed for academic and educational purposes as part of the BS Computer Science Machine Learning semester project at FUUAST Islamabad.

---

## 14. Future Improvements

Possible future improvements, outside the initial project scope, include:

- Supporting additional waste categories.
- Improving model performance with more training data.
- Deploying the application online.
- Exploring real-world waste classification scenarios.

---

**Developed by:** Shujaat Karim

**Project:** SortBot AI — Intelligent Waste Classification and Sorting System

**University:** Federal Urdu University of Arts, Science & Technology (FUUAST), Islamabad