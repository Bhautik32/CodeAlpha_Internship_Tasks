#TASK 1: Credit Scoring Model

import gradio as gr
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

# Conversion factor: 1 dataset unit (DM) ≈ ₹80
INR_SCALE = 80.0

# 1. Load & Prepare Dataset
credit_data = fetch_openml(name='credit-g', version=1, as_frame=True)
df = credit_data.frame.copy()
df['target'] = df['class'].map({'good': 1, 'bad': 0})
df.drop(columns=['class'], inplace=True)

selected_features = [
    'age', 'credit_amount', 'duration', 'existing_credits',
    'checking_status', 'credit_history', 'purpose', 'savings_status', 'employment'
]
X = df[selected_features].copy()
y = df['target']

# Feature Engineering
X['monthly_installment_est'] = X['credit_amount'] / X['duration']
X['credit_per_existing_loan'] = X['credit_amount'] / (X['existing_credits'] + 1)

num_cols = ['age', 'credit_amount', 'duration', 'existing_credits', 'monthly_installment_est', 'credit_per_existing_loan']
cat_cols = ['checking_status', 'credit_history', 'purpose', 'savings_status', 'employment']

# 2. Preprocessing & Model Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42))
])

model_pipeline.fit(X_train, y_train)

# 3. Print Evaluation Metrics
y_pred = model_pipeline.predict(X_test)
y_prob = model_pipeline.predict_proba(X_test)[:, 1]
print("=== Model Evaluation Metrics ===")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}\n")

# 4. Indian Rupee (₹) Dropdown Choices
checking_choices = [
    ("Overdrawn (< ₹0)", "<0"),
    ("Low Balance (₹0 to ₹16,000)", "0<=X<200"),
    ("Healthy Balance (₹16,000 or more)", ">=200"),
    ("No Checking Account", "no checking")
]

history_choices = [
    ("No Prior Credits / All Paid", "no credits/all paid"),
    ("All Loans at This Bank Paid", "all paid"),
    ("Existing Loans Paid On Time", "existing paid"),
    ("Delayed Payments Previously", "delayed previously"),
    ("Critical / Other Existing Credits", "critical/other existing credit")
]

purpose_choices = [
    ("New Car", "new car"),
    ("Used Car", "used car"),
    ("Furniture / Equipment", "furniture/equipment"),
    ("Radio / TV / Electronics", "radio/tv"),
    ("Domestic Appliances", "domestic appliance"),
    ("Home / Vehicle Repairs", "repairs"),
    ("Education", "education"),
    ("Job Retraining", "retraining"),
    ("Business", "business"),
    ("Other", "other")
]

savings_choices = [
    ("Less than ₹8,000", "<100"),
    ("₹8,000 to ₹40,000", "100<=X<500"),
    ("₹40,000 to ₹80,000", "500<=X<1000"),
    ("₹80,000 or more", ">=1000"),
    ("No Known Savings", "no known savings")
]

employment_choices = [
    ("Unemployed", "unemployed"),
    ("Less than 1 Year", "<1"),
    ("1 to 4 Years", "1<=X<4"),
    ("4 to 7 Years", "4<=X<7"),
    ("7 Years or More", ">=7")
]

# 5. Prediction Function
def predict_creditworthiness(
    age, credit_amount_inr, duration, existing_credits,
    checking_status, credit_history, purpose, savings_status, employment
):
    scaled_amount = credit_amount_inr / INR_SCALE
    monthly_emi_inr = credit_amount_inr / duration

    input_df = pd.DataFrame([{
        'age': age,
        'credit_amount': scaled_amount,
        'duration': duration,
        'existing_credits': existing_credits,
        'checking_status': checking_status,
        'credit_history': credit_history,
        'purpose': purpose,
        'savings_status': savings_status,
        'employment': employment,
        'monthly_installment_est': scaled_amount / duration,
        'credit_per_existing_loan': scaled_amount / (existing_credits + 1)
    }])

    prob_good = model_pipeline.predict_proba(input_df)[0][1]
    prediction = "CREDITWORTHY (Low Risk)" if prob_good >= 0.5 else "HIGH RISK (Likely to Default)"

    return (
        f"{prediction}\n"
        f"Creditworthiness Score: {prob_good * 100:.1f}%\n"
        f"Estimated Monthly EMI: ₹{monthly_emi_inr:,.0f}"
    )

# 6. Gradio Interface
demo = gr.Interface(
    fn=predict_creditworthiness,
    inputs=[
        gr.Slider(18, 75, value=42, step=1, label="Applicant Age"),
        gr.Number(value=250000, label="Requested Loan Amount (₹ INR)"),
        gr.Slider(6, 72, value=18, step=6, label="Loan Duration (Months)"),
        gr.Slider(1, 4, value=1, step=1, label="Active Loans at This Bank (Including Current)"),
        gr.Dropdown(choices=checking_choices, value=">=200", label="Checking Account Balance"),
        gr.Dropdown(choices=history_choices, value="all paid", label="Credit History"),
        gr.Dropdown(choices=purpose_choices, value="new car", label="Loan Purpose"),
        gr.Dropdown(choices=savings_choices, value=">=1000", label="Savings Account Balance"),
        gr.Dropdown(choices=employment_choices, value="1<=X<4", label="Employment Duration"),
    ],
    outputs=gr.Textbox(label="Assessment Result", lines=3),
    title="Credit Scoring & Risk Prediction System (INR)",
    description="Enter applicant financial details in Indian Rupees (₹) to predict creditworthiness using a Random Forest Classifier."
)

if __name__ == "__main__":
    demo.launch(share=True, quiet=True)