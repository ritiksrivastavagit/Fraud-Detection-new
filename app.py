import streamlit as st
import joblib
import pandas as pd
from pp import preprocess_input

st.set_page_config(page_title="Loan Fraud Prediction (Demo)", layout="centered")
st.title("Loan Application Fraud Score (Demo)")

# Load model package
pkg = joblib.load("model.pkl")
model = pkg["model"]
scaler = pkg["numeric_scaler"]
model_cols = pkg["feature_columns"]

st.sidebar.header("Applicant / Transaction inputs")

# Numeric inputs
loan_amount_requested = st.sidebar.number_input("Loan Amount Requested", min_value=100, max_value=10_000_000, value=50000, step=1000)
monthly_income = st.sidebar.number_input("Monthly Income", min_value=0, max_value=1_000_000, value=40000, step=500)
loan_tenure_months = st.sidebar.number_input("Loan Tenure (months)", min_value=6, max_value=360, value=60)
interest_rate_offered = st.sidebar.number_input("Interest Rate (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.1)
cibil_score = st.sidebar.number_input("CIBIL / Credit Score", min_value=300, max_value=900, value=700)
existing_emis_monthly = st.sidebar.number_input("Existing EMIs (monthly)", min_value=0, max_value=100000, value=5000)
applicant_age = st.sidebar.number_input("Applicant Age", min_value=18, max_value=100, value=35)
number_of_dependents = st.sidebar.number_input("Number of Dependents", min_value=0, max_value=10, value=0)
debt_to_income_ratio = st.sidebar.number_input("Debt-to-Income Ratio (0-1)", min_value=0.0, max_value=1.0, value=0.2, step=0.01)

txn_count_before_app = st.sidebar.number_input("Past txn count", min_value=0, max_value=5000, value=10)
txn_avg_amount = st.sidebar.number_input("Avg txn amount", min_value=0.0, max_value=1_000_000.0, value=2000.0, step=10.0)
txn_total_amount = st.sidebar.number_input("Total txn amount", min_value=0.0, max_value=1_000_000_000.0, value=50000.0, step=100.0)
txn_failed_count = st.sidebar.number_input("Failed txn count", min_value=0, max_value=100, value=0)
txn_international_count = st.sidebar.number_input("International txn count", min_value=0, max_value=50, value=0)
txn_avg_balance_after = st.sidebar.number_input("Avg balance after txn", min_value=0.0, max_value=1_000_000_000.0, value=20000.0, step=100.0)
txn_distinct_merchants = st.sidebar.number_input("Distinct merchants", min_value=0, max_value=5000, value=5)
txn_distinct_devices = st.sidebar.number_input("Distinct devices", min_value=0, max_value=100, value=1)

# Categorical inputs
gender = st.sidebar.selectbox("Gender", ["Male","Female","Other"])
loan_type = st.sidebar.selectbox("Loan Type", ["Personal","Home","Auto","Gold","Education","Business"])
employment_status = st.sidebar.selectbox("Employment Status", ["Salaried","Self-Employed","Unemployed","Retired"])
property_ownership_status = st.sidebar.selectbox("Property Ownership", ["Owned","Rented","Mortgaged","Other"])
purpose_of_loan = st.sidebar.selectbox("Purpose of Loan", ["Debt Consolidation","Home Improvement","Wedding","Education","Medical","Business","Other"])

input_dict = {
    "loan_amount_requested": loan_amount_requested,
    "monthly_income": monthly_income,
    "loan_tenure_months": loan_tenure_months,
    "interest_rate_offered": interest_rate_offered,
    "cibil_score": cibil_score,
    "existing_emis_monthly": existing_emis_monthly,
    "applicant_age": applicant_age,
    "number_of_dependents": number_of_dependents,
    "debt_to_income_ratio": debt_to_income_ratio,
    "txn_count_before_app": txn_count_before_app,
    "txn_avg_amount": txn_avg_amount,
    "txn_total_amount": txn_total_amount,
    "txn_failed_count": txn_failed_count,
    "txn_international_count": txn_international_count,
    "txn_avg_balance_after": txn_avg_balance_after,
    "txn_distinct_merchants": txn_distinct_merchants,
    "txn_distinct_devices": txn_distinct_devices,
    "gender": gender,
    "loan_type": loan_type,
    "employment_status": employment_status,
    "property_ownership_status": property_ownership_status,
    "purpose_of_loan": purpose_of_loan
}

if st.button("Score Application"):
    X = preprocess_input(input_dict)  # returns a df with the one-hot columns and numerics
    # align to model columns
    for c in model_cols:
        if c not in X.columns:
            X[c] = 0
    X = X[model_cols]
    # scale numeric columns using scaler in the pkg
    # pkg scaler expects the numeric columns used in training; we assume same column names present
    # We stored scaler inside model.pkl as 'numeric_scaler' and applied to training numeric columns
    # Identify numeric columns as those that are in model_cols and are numeric in X
    numeric_cols = [c for c in X.columns if X[c].dtype.kind in "fi"]
    # scale using scaler from package: scaler.transform expects same ordering; apply carefully
    try:
        X_scaled = X.copy()
        X_scaled[numeric_cols] = pkg["numeric_scaler"].transform(X_scaled[numeric_cols])
    except Exception as e:
        X_scaled = X.copy()
    prob = pkg["model"].predict_proba(X_scaled)[:,1][0]
    st.metric("Predicted Fraud Probability", f"{prob:.2%}")
    threshold = st.slider("Select decision threshold", 0.01, 0.99, 0.5, 0.01)
    label = "fraud" if prob >= threshold else "no-fraud"
    st.write("Predicted label (thresholded):", label)
    st.write("")
    st.write("Note: This is a demo model trained on synthetic data. Replace model.pkl with your production model for real scores.")
