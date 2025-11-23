import json
import pandas as pd
import numpy as np

# Load expected feature list (raw: numeric + categorical)
with open("feature_columns.json", "r") as f:
    RAW_FEATURES = json.load(f)

# Define known categories for categorical features.
# Update these to match your real data if available.
KNOWN = {
    "gender": ["Male", "Female", "Other"],
    "loan_type": ["Personal", "Home", "Auto", "Gold", "Education", "Business"],
    "employment_status": ["Salaried", "Self-Employed", "Unemployed", "Retired"],
    "property_ownership_status": ["Owned", "Rented", "Mortgaged", "Other"],
    "purpose_of_loan": ["Debt Consolidation","Home Improvement","Wedding","Education","Medical","Business","Other"]
}

def _onehot_row(prefix, value):
    """Return a dict of one-hot columns for a single categorical value"""
    out = {}
    if value is None:
        return out
    safe = str(value).strip()
    for cat in KNOWN.get(prefix, []):
        key = f"{prefix}__{cat}"
        out[key] = 1 if safe == cat else 0
    return out

def preprocess_input(input_dict):
    """
    input_dict: dictionary of raw inputs (numbers & strings).
    Returns: pandas.DataFrame with model-ready columns (numeric scaled not applied here).
    NOTE: This function creates the same column order used during training in the sample generator.
    For production, ensure columns and ordering exactly match saved models.
    """
    # Start with numeric features (use 0 as default where missing)
    numeric_fields = [
        "loan_amount_requested", "monthly_income", "loan_tenure_months",
        "interest_rate_offered", "cibil_score", "existing_emis_monthly",
        "applicant_age", "number_of_dependents", "debt_to_income_ratio",
        "txn_count_before_app", "txn_avg_amount", "txn_total_amount",
        "txn_failed_count", "txn_international_count", "txn_avg_balance_after",
        "txn_distinct_merchants", "txn_distinct_devices"
    ]
    row = {}
    for nf in numeric_fields:
        val = input_dict.get(nf, None)
        try:
            row[nf] = float(val) if val is not None else 0.0
        except:
            row[nf] = 0.0

    # Add one-hot categorical columns using KNOWN categories
    for cat_col in ["gender", "loan_type", "employment_status", "property_ownership_status", "purpose_of_loan"]:
        # ensure all possible columns exist (0 default)
        for c in KNOWN.get(cat_col, []):
            row[f"{cat_col}__{c}"] = 0
        v = input_dict.get(cat_col, None)
        if v is not None:
            key = str(v).strip()
            # set matching one-hot if exists
            for c in KNOWN.get(cat_col, []):
                if key == c:
                    row[f"{cat_col}__{c}"] = 1

    # Ensure deterministic column order: numeric_fields then sorted onehot names
    onehot_cols = []
    for cat_col in ["gender", "loan_type", "employment_status", "property_ownership_status", "purpose_of_loan"]:
        for c in KNOWN.get(cat_col, []):
            onehot_cols.append(f"{cat_col}__{c}")

    cols = numeric_fields + onehot_cols
    df = pd.DataFrame([row], columns=cols)
    return df
