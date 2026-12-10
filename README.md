# CodeAlpha Internship Machine Learning Projects

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-F7931E.svg)
![TensorFlow](https://img.shields.io/badge/Library-TensorFlow-FF6F00.svg)
![Gradio](https://img.shields.io/badge/UI-Gradio-orange.svg)

A collection of machine learning applications developed for the CodeAlpha Data Science Internship. The repository includes credit risk assessment, disease risk prediction, and handwritten digit recognition through interactive Gradio interfaces.

> [!IMPORTANT]
> The medical and credit applications are for educational purposes only. They must not replace professional financial or medical advice or be used as the sole basis for real-world decisions.

## Table of Contents

- [Projects](#projects)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [1. Credit Scoring Model](#1-credit-scoring-model)
- [2. Disease Prediction](#2-disease-prediction)
- [3. Handwritten Character Recognition](#3-handwritten-character-recognition)
- [Future Improvements](#future-improvements)
- [License](#license)

## Projects

| Task | Project | Dataset | Model | Interface |
|---|---|---|---|---|
| 1 | Credit Scoring Model | German Credit Data (`credit-g`) | Random Forest | Gradio |
| 3 | Heart Disease Prediction | UCI Heart Disease (OpenML 53) | Logistic Regression, SVM, Random Forest, XGBoost | Gradio |
| 4 | Handwritten Character Recognition | MNIST | Convolutional Neural Network | Gradio |

## Project Structure

```text
CodeAlpha_Intern_Tasks/
|
|-- CodeAlpha_Credit_Scoring_Model.py
|-- CodeAlpha_Disease_Prediction_from_Medical_Data.py
|-- CodeAlpha_Handwritten_Character_Recognition.py
|-- README.md
```

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Gradio
- Pillow
- OpenML

## Installation

### Prerequisites

- Python 3.8 or higher
- `pip`
- Internet access for downloading datasets and Python packages

### 1. Clone the repository

```bash
git clone https://github.com/Bhautik32/CodeAlpha_Internship_Tasks.git
cd CodeAlpha_Intern_Tasks
```

### 2. Create a virtual environment

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install gradio pandas numpy scikit-learn xgboost tensorflow pillow
```

## How to Run

Run one project at a time from the repository directory.

### Credit Scoring

```bash
python CodeAlpha_Credit_Scoring_Model.py
```

### Disease Prediction

```bash
python CodeAlpha_Disease_Prediction_from_Medical_Data.py
```

### Handwritten Character Recognition

```bash
python CodeAlpha_Handwritten_Character_Recognition.py
```

Each application starts a local Gradio server and may also generate a public share link. A local URL such as `http://127.0.0.1:7860` is printed in the terminal.

## 1. Credit Scoring Model

### Overview

An interactive credit assessment application that predicts whether an applicant is likely to be creditworthy using the German Credit dataset. The project converts dataset units into Indian Rupees for the interface and creates an interactive Indian-context loan assessment.

### Features

- Loads the `credit-g` dataset from OpenML
- Creates engineered features for estimated monthly installment and credit per existing loan
- Uses numerical scaling and categorical one-hot encoding
- Trains a Random Forest classifier
- Reports Precision, Recall, F1-score, and ROC-AUC
- Accepts loan details in Indian Rupees
- Returns a creditworthiness category, confidence score, and estimated monthly EMI

### Workflow

1. Load and prepare the German Credit dataset.
2. Map the `good` and `bad` labels to binary classes.
3. Engineer monthly installment and loan-burden features.
4. Apply scaling and categorical encoding.
5. Split the data using a stratified 80/20 train-test split.
6. Train and evaluate a Random Forest model.
7. Launch an interactive Gradio interface.

### Input Features

- Applicant age
- Requested loan amount
- Loan duration
- Existing loan count
- Checking account status
- Credit history
- Loan purpose
- Savings status
- Employment duration

### Important Note

This project is an educational demonstration and must not be used to approve or reject real credit applications.

## 2. Disease Prediction

### Overview

An interactive heart disease risk-screening application that uses nine clinical attributes and compares four supervised classification algorithms.

### Features

- Loads the UCI Heart Disease dataset from OpenML using data ID `53`
- Handles missing numerical values with median imputation
- Handles missing categorical values with most-frequent imputation
- Standardizes numerical features
- Applies one-hot encoding to categorical features
- Compares Logistic Regression, SVM, Random Forest, and XGBoost
- Reports Accuracy, Precision, Recall, F1-score, and ROC-AUC
- Uses Random Forest for the Gradio prediction interface

### Workflow

1. Load the UCI Heart Disease dataset.
2. Convert the target labels into binary classes.
3. Select nine relevant clinical features.
4. Apply preprocessing to numerical and categorical columns.
5. Split the data using a stratified 80/20 train-test split.
6. Train and evaluate four classification models.
7. Launch the interactive heart disease risk interface.

### Models Compared

| Model | Purpose |
|---|---|
| Logistic Regression | Linear baseline classifier |
| Support Vector Machine (SVM) | Non-linear boundary-based classifier |
| Random Forest | Ensemble classifier using decision trees |
| XGBoost | Gradient-boosted ensemble classifier |

### Input Features

| Feature | Description |
|---|---|
| Age | Patient age in years |
| Sex | Male or female |
| Chest Pain Type | Typical, atypical, non-anginal, or asymptomatic |
| Resting Blood Pressure | Blood pressure in mm Hg |
| Serum Cholesterol | Cholesterol level in mg/dL |
| Fasting Blood Sugar | Greater than 120 mg/dL or not |
| Maximum Heart Rate | Maximum heart rate achieved |
| Exercise-Induced Angina | Presence or absence |
| Oldpeak | ST depression induced by exercise |

The interface predicts **Elevated Risk** at a probability of 50% or higher and **Low Risk** below 50%.

> [!NOTE]
> This model is not a medical diagnosis and must not replace consultation with a qualified healthcare professional.

## 3. Handwritten Character Recognition

### Overview

A handwritten digit recognition application based on a Convolutional Neural Network. Users draw a digit from 0 to 9, and the model returns the top predicted digits and confidence values.

### Features

- Automatically downloads and loads the MNIST dataset
- Normalizes image pixels from 0–255 to 0–1
- Builds and trains a TensorFlow/Keras CNN
- Uses convolution, pooling, flattening, and dropout layers
- Provides a Gradio sketchpad
- Returns confidence scores for the top three predictions
- Reports test accuracy and a complete classification report

### Workflow

1. Load the MNIST training and test datasets.
2. Normalize and reshape the images.
3. Build a CNN with convolution and pooling layers.
4. Train the model for five epochs.
5. Evaluate the model on the test dataset.
6. Launch a drawing interface for real-time predictions.

### Model Architecture

```text
Input (28 x 28 x 1)
Conv2D (32 filters)
MaxPooling
Conv2D (64 filters)
MaxPooling
Flatten
Dropout (30%)
Dense (128 units)
Dense (10 units, Softmax)
```

## Future Improvements

- Add unified dependency and environment configuration
- Add saved and reusable trained models
- Add confusion matrices and ROC curve visualizations
- Apply cross-validation and hyperparameter tuning
- Add model explainability and feature-importance reports
- Improve input validation and user feedback
- Add automated tests for preprocessing and prediction
- Add screenshot examples or demo GIFs
- Extend disease and credit models with larger, more representative datasets

## License

This repository is developed for educational and internship purposes. Dataset and third-party library terms remain applicable.
