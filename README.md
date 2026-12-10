# CodeAlpha Intern Task - Disease Prediction from Medical Data

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![Scikit-learn](https://img.shields.io/badge/Library-Scikit--learn-F7931E.svg)
![Gradio](https://img.shields.io/badge/UI-Gradio-orange.svg)

An interactive machine learning application that predicts heart disease risk using the UCI Heart Disease dataset. The project trains and compares four classification algorithms and provides a clean Gradio web interface for real-time clinical-risk screening.

> [!IMPORTANT]
> This application is for educational purposes only. It does not provide a medical diagnosis and must not replace advice from a qualified healthcare professional.

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Models Compared](#models-compared)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Using the Application](#using-the-application)
- [Input Features](#input-features)
- [Evaluation Metrics](#evaluation-metrics)
- [Technology Stack](#technology-stack)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [License](#license)

## Project Overview

The system uses nine clinical attributes to estimate the probability of heart disease. It preprocesses numerical and categorical data, evaluates multiple machine learning models, and uses Random Forest as the primary model for predictions shown in the web interface.

The application is designed as a CodeAlpha internship data science project and demonstrates:

- Dataset loading through OpenML
- Data preprocessing and feature engineering
- Supervised classification
- Model comparison
- Performance evaluation
- Interactive prediction with Gradio

## Features

- Automatic download of the UCI Heart Disease dataset
- Handles missing values using median or most-frequent imputation
- Standardizes numerical features and encodes categorical features
- Compares Logistic Regression, SVM, Random Forest, and XGBoost
- Reports Accuracy, Precision, Recall, F1-score, and ROC-AUC
- Provides a human-readable Gradio interface
- Returns both a risk category and estimated risk probability
- Uses Random Forest for the final interactive prediction

## Machine Learning Workflow

1. Load the UCI Heart Disease dataset from OpenML.
2. Convert the original target labels into binary classes:
   - `1`: Heart disease indicators detected
   - `0`: No heart disease indicators detected
3. Select nine clinically meaningful input features.
4. Convert numerical columns to numeric values and categorical columns to coded strings.
5. Split the data into training and testing sets using stratification.
6. Build a preprocessing pipeline:
   - Median imputation and scaling for numerical features
   - Most-frequent imputation and one-hot encoding for categorical features
7. Train and evaluate four classification models.
8. Use Random Forest as the primary model for the Gradio interface.

## Models Compared

| Model | Purpose |
|---|---|
| Logistic Regression | Linear baseline classifier |
| Support Vector Machine (SVM) | Non-linear boundary-based classifier |
| Random Forest | Ensemble classifier using multiple decision trees |
| XGBoost | Gradient-boosted ensemble classifier |

Random Forest is used for interactive predictions because the application is configured to use its trained pipeline.

## Dataset

- **Dataset:** UCI Heart Disease / Statlog dataset
- **OpenML data ID:** `53`
- **Original records:** 270
- **Features used:** 9
- **Target:** Binary heart disease status
- **Test split:** 20% of the dataset
- **Training split:** 80% of the dataset

The original dataset is loaded directly with `fetch_openml`, so no manual CSV download is required.

## Project Structure

```text
CodeAlpha_Intern_Tasks/
|
|-- CodeAlpha_Disease_Prediction_from_Medical_Data.py
|-- README.md
```

## Installation

### Prerequisites

- Python 3.8 or higher
- `pip`
- Internet access for downloading the OpenML dataset and Python packages

### 1. Clone the repository

```bash
git clone <your-repository-url>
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
pip install gradio pandas numpy scikit-learn xgboost
```

## How to Run

From the `CodeAlpha_Intern_Tasks` directory, execute:

```bash
python CodeAlpha_Disease_Prediction_from_Medical_Data.py
```

The script will:

1. Download the dataset.
2. Train all four models.
3. Print the model comparison table in the terminal.
4. Start a local Gradio interface.
5. Create a public Gradio share link when available.

The terminal will display a local URL, typically:

```text
http://127.0.0.1:7860
```

## Using the Application

1. Open the local or public Gradio URL.
2. Enter or select the patient's clinical values.
3. Submit the form.
4. Review the predicted risk category and estimated probability.

The prediction threshold is `0.5`:

- Probability greater than or equal to 50%: Elevated risk
- Probability below 50%: Low risk

## Input Features

| Feature | Type | Description |
|---|---|---|
| Age | Numeric | Patient age in years |
| Sex | Categorical | Male or female |
| Chest Pain Type | Categorical | Typical angina, atypical angina, non-anginal pain, or asymptomatic |
| Resting Blood Pressure | Numeric | Resting blood pressure in mm Hg |
| Serum Cholesterol | Numeric | Cholesterol level in mg/dL |
| Fasting Blood Sugar | Categorical | Whether fasting blood sugar is greater than 120 mg/dL |
| Maximum Heart Rate | Numeric | Maximum heart rate achieved in bpm |
| Exercise-Induced Angina | Categorical | Presence or absence of angina during exercise |
| Oldpeak | Numeric | ST depression induced by exercise |

## Evaluation Metrics

The following metrics are printed for every trained model:

- **Accuracy:** Overall proportion of correct predictions
- **Precision:** Correct positive predictions divided by all positive predictions
- **Recall:** Correct positive predictions divided by all actual positive cases
- **F1-score:** Harmonic mean of precision and recall
- **ROC-AUC:** Ability to distinguish between positive and negative classes

The final values depend on the dataset version and runtime environment.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Gradio
- OpenML

## Limitations

- The model is trained on a small and older medical dataset.
- Predictions are not validated for use as a clinical decision system.
- The interface uses a binary classification threshold that may not suit all clinical scenarios.
- The dataset may not represent all populations or demographic groups.
- Missing and unobserved variables can significantly affect prediction quality.
- The application can report an estimated probability but cannot determine a definitive diagnosis.

## Future Improvements

- Add confusion matrices and ROC curve visualizations
- Export model performance reports
- Use cross-validation and hyperparameter tuning
- Persist the trained model and preprocessing pipeline
- Add class calibration and explainability tools
- Include input validation and medical-value range warnings
- Train on a larger and more representative dataset
- Add unit tests for preprocessing and inference

## License

This project is developed for educational and internship purposes. Dataset terms and third-party library licenses remain applicable.
