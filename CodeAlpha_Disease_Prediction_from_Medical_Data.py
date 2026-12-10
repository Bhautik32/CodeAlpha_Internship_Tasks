#TASK 4: Disease Prediction from Medical Data

import gradio as gr
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# 1. Load UCI Heart Disease (Statlog) Dataset via OpenML (Exact 13 clinical features + target)
print("Loading Heart Disease dataset...")
heart_data = fetch_openml(data_id=53, as_frame=True, parser='auto')
df = heart_data.frame.copy()

# Map target ('present' -> 1, 'absent' -> 0)
target_col = df.columns[-1]
df['target'] = df[target_col].apply(lambda v: 1 if str(v).lower() in ['present', '1', '2', '3', '4'] else 0)
df.drop(columns=[target_col], inplace=True)

# Assign exact standard UCI column names (13 features + 1 target = 14 columns)
df.columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
]

# Select intuitive clinical features for modeling & UI
features = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'thalach', 'exang', 'oldpeak']
X = df[features].copy()
y = df['target']

num_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
cat_cols = ['sex', 'cp', 'fbs', 'exang']

for col in num_cols:
    X[col] = pd.to_numeric(X[col], errors='coerce')
for col in cat_cols:
    X[col] = X[col].astype(float).astype(int).astype(str)

# 2. Preprocessing Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), num_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), cat_cols)
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train & Compare All 4 PDF-Specified Algorithms
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Support Vector Machine (SVM)": SVC(probability=True, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, eval_metric='logloss', random_state=42)
}

results = []
trained_pipelines = {}

for name, clf in models.items():
    pipe = Pipeline([('preprocessor', preprocessor), ('classifier', clf)])
    pipe.fit(X_train, y_train)
    trained_pipelines[name] = pipe

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1-Score": round(f1_score(y_test, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4)
    })

print("\n=== Disease Prediction Model Comparison ===")
print(pd.DataFrame(results).to_string(index=False), "\n")

# Use Random Forest as the primary inference model for the UI
best_model = trained_pipelines["Random Forest"]

# 4. Human-Readable Dropdown Choices (Matching integer string codes '0', '1', '2', '3', '4')
sex_choices = [("Male", "1"), ("Female", "0")]
cp_choices = [
    ("Typical Angina (Heart-Related Chest Pain)", "1"),
    ("Atypical Angina", "2"),
    ("Non-Anginal Pain", "3"),
    ("Asymptomatic (No Chest Pain)", "4")
]
fbs_choices = [
    ("No (<= 120 mg/dL)", "0"),
    ("Yes (> 120 mg/dL)", "1")
]
exang_choices = [
    ("No", "0"),
    ("Yes", "1")
]

# 5. Prediction Function for Gradio UI
def predict_heart_disease(age, sex, cp, trestbps, chol, fbs, thalach, exang, oldpeak):
    input_df = pd.DataFrame([{
        'age': float(age),
        'sex': str(sex),
        'cp': str(cp),
        'trestbps': float(trestbps),
        'chol': float(chol),
        'fbs': str(fbs),
        'thalach': float(thalach),
        'exang': str(exang),
        'oldpeak': float(oldpeak)
    }])

    prob_disease = best_model.predict_proba(input_df)[0][1]
    status = "ELEVATED RISK (Heart Disease Indicators Detected)" if prob_disease >= 0.5 else "LOW RISK (No Strong Indicators Detected)"

    return (
        f"{status}\n"
        f"Estimated Risk Probability: {prob_disease * 100:.1f}%\n"
        f"Note: Educational ML model output only — not a medical diagnosis."
    )

# 6. Build Clean Gradio Interface
demo = gr.Interface(
    fn=predict_heart_disease,
    inputs=[
        gr.Slider(20, 85, value=52, step=1, label="Patient Age (Years)"),
        gr.Dropdown(choices=sex_choices, value="1", label="Biological Sex"),
        gr.Dropdown(choices=cp_choices, value="3", label="Chest Pain Type"),
        gr.Slider(90, 200, value=125, step=1, label="Resting Blood Pressure (mm Hg)"),
        gr.Slider(120, 450, value=210, step=5, label="Serum Cholesterol (mg/dL)"),
        gr.Dropdown(choices=fbs_choices, value="0", label="Fasting Blood Sugar > 120 mg/dL"),
        gr.Slider(70, 210, value=155, step=1, label="Maximum Heart Rate Achieved (bpm)"),
        gr.Dropdown(choices=exang_choices, value="0", label="Exercise-Induced Chest Pain (Angina)"),
        gr.Slider(0.0, 6.0, value=0.8, step=0.1, label="ST Depression Induced by Exercise (Oldpeak)")
    ],
    outputs=gr.Textbox(label="Risk Screening Result", lines=3),
    title="Heart Disease Risk Prediction System",
    description="Educational ML screening tool trained on the UCI Heart Disease dataset comparing Logistic Regression, SVM, Random Forest, and XGBoost."
)

if __name__ == "__main__":
    demo.launch(share=True, quiet=True)