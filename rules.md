# SortBot AI — Project Development Rules

## 1. Project Information

- **Project Name:** SortBot AI
- **Project Description:** Intelligent Waste Classification and Sorting System
- **Academic Level:** BS Computer Science Semester Project
- **University:** Federal Urdu University of Arts, Science & Technology (FUUAST), Islamabad
- **Department:** Computer Science
- **Course:** Machine Learning
- **Delivered to:** Dr. Fakhra Kashif
- **Developer:** Shujaat Karim
- **Primary Model:** MobileNetV2

## 2. Project Overview

Build a simple machine learning application called **SortBot AI**.

The application should allow users to upload an image of waste, classify it into one of four categories, display the prediction confidence, and recommend the appropriate recycling bin.

The project must remain simple, functional, and suitable for an undergraduate Machine Learning semester project.

## 3. Waste Categories

Use exactly these four categories:

1. Cardboard
2. Glass
3. Metal
4. Plastic

Do not add additional categories.

## 4. Machine Learning Model

Use **MobileNetV2 with Transfer Learning**.

Requirements:

- Use pretrained ImageNet weights.
- Freeze the base MobileNetV2 layers initially.
- Add a simple classification layer for the four waste categories.
- Use TensorFlow/Keras.
- Use the TrashNet dataset, filtered to the four selected categories.
- Resize images to 224 × 224 pixels.
- Convert images to RGB.
- Apply MobileNetV2 preprocessing consistently during training and prediction.
- Train and evaluate the model using the prepared dataset.

Do not train a model from scratch or introduce unnecessary algorithms.

## 5. Dataset Requirements

Use the TrashNet dataset and include only:

- Cardboard
- Glass
- Metal
- Plastic

Keep the dataset organized separately from the application code.

Do not include unnecessary datasets or duplicate image files. If the dataset is downloaded separately through Kaggle, document where it should be placed.

## 6. Model Evaluation

Evaluate the trained model using:

- Training accuracy
- Validation accuracy
- Training and validation loss
- Confusion matrix
- Precision
- Recall
- F1-score

Use actual results obtained during training. Never invent or manually assume performance results.

## 7. Application Requirements

Build the application using **Streamlit**.

The application must:

1. Allow users to upload a waste image.
2. Display a preview of the uploaded image.
3. Classify the image using the trained MobileNetV2 model.
4. Display the predicted waste category.
5. Display prediction confidence as a percentage.
6. Recommend the appropriate recycling bin.
7. Allow users to upload another image.

If confidence is below 60%, show a simple message indicating that the prediction is uncertain and should be checked manually.

Do not present confidence as a guarantee of correctness.

## 8. Recycling Recommendations

Use the following mapping:

| Predicted Category | Recommended Bin |
|---|---|
| Cardboard | Cardboard Recycling Bin |
| Glass | Glass Recycling Bin |
| Metal | Metal Recycling Bin |
| Plastic | Plastic Recycling Bin |

Mention that recycling acceptance may vary depending on local recycling facilities.

## 9. Application Design and Branding

Create a clean, modern, simple interface using a green and white theme.

Display the following information:

- **Project Name:** SortBot AI
- **Subtitle:** Intelligent Waste Classification and Sorting System
- **Developer:** Shujaat Karim
- **University:** Federal Urdu University of Arts, Science & Technology (FUUAST), Islamabad
- **Department:** Computer Science
- **Course:** Machine Learning
- **Delivered to:** Dr. Fakhra Kashif

Use the official FUUAST Islamabad university logo. Do not create or modify a fake university logo. If the official logo is unavailable, request the logo file or use a clearly identified temporary placeholder.

Keep the interface straightforward. Avoid unnecessary animations, dashboards, extra pages, or complicated design elements.

## 10. Recommended Project Folder Structure

Organize the project using the following folder structure:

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
└── assets/
    └── fuuast_logo.png
```

### Folder and File Responsibilities

**Root folder**

- `app.py`: Main Streamlit application.
- `requirements.txt`: Required Python libraries.
- `README.md`: Project introduction, setup instructions, and how to run the application.
- `rules.md`: Project requirements and development instructions.

**dataset/**

- Contains `README.md` explaining how to download and organize the TrashNet dataset.
- Keep the four selected categories organized consistently.
- Do not include unnecessary duplicate dataset files.
- The actual dataset can remain in Kaggle during training and does not need to be copied into the project if it is not required by the application.

**models/**

- Contains the trained MobileNetV2 model saved as `sortbot_model.keras`.

**config/**

- Contains `class_names.json`, which stores the four class names in the correct prediction order.

**notebooks/**

- Contains `SortBot_AI_Training.ipynb`, where dataset preparation, model training, and evaluation are performed.

**utils/**

- `preprocessing.py`: Handles image preprocessing consistently.
- `prediction.py`: Handles model prediction and related processing.

**assets/**

- Contains the official FUUAST logo used in the application.

Keep these files separate and easy to understand. Do not create additional files unless they are genuinely necessary.

## 11. Technical Requirements

Use only the necessary libraries:

- TensorFlow/Keras
- Streamlit
- NumPy
- Pillow
- scikit-learn

Keep the implementation readable and avoid unnecessary dependencies.

Ensure image preprocessing, category ordering, and prediction mapping remain consistent between model training and the application.

## 12. Development and Training Workflow

Follow this order:

1. Prepare the TrashNet dataset.
2. Filter the four selected categories.
3. Train the MobileNetV2 classification model in a Kaggle Notebook.
4. Evaluate the model using actual results.
5. Save the trained model as `sortbot_model.keras`.
6. Save the class mapping as `class_names.json`.
7. Place the trained model and configuration file in their respective folders.
8. Build the Streamlit application.
9. Integrate the trained model with the application.
10. Test all four categories.
11. Verify predictions and recycling recommendations.
12. Prepare the project demonstration.

The application must load the saved model. It must not retrain the model whenever the application starts.

## 13. Scope Restrictions

Do not add:

- Robotic arms or physical sorting mechanisms
- Arduino or IoT hardware
- Conveyor belts or sensors
- User authentication
- Databases
- Payment systems
- Multiple machine learning models
- Unnecessary APIs or external services
- Unrelated features

This is an image-based waste classification application, not a physical waste-sorting machine.

## 14. Final Objective

Deliver a working and presentable undergraduate Machine Learning project that demonstrates:

- Image classification
- Transfer learning using MobileNetV2
- Dataset preparation and preprocessing
- Model training and evaluation
- Prediction with confidence scores
- Practical recycling recommendations

The final application should be easy to run, understand, demonstrate, and present academically.

## 15. Important Development Instructions

- Prioritize a working prototype over unnecessary features.
- Keep the code clean and understandable.
- Do not add complicated functionality.
- Do not fabricate model results.
- Ensure all file paths work with the recommended folder structure.
- Make the project easy to explain during the academic presentation.
- Do not add unnecessary files or dependencies.
- Do not change the four selected waste categories.
- Keep the application and training notebook consistent.