# Loan Fraud Detection - Streamlit Demo

This repository contains a demo Streamlit app for scoring loan applications for fraud.
Files:
- app.py          : Streamlit app
- pp.py           : Preprocessing helper converts user inputs into model features
- model.pkl       : Trained XGBoost model and scaler (demo; replace with your model)
- feature_columns.json : Raw feature list used during generation
- requirements.txt

How to run locally:
1. python -m venv venv
2. source venv/bin/activate   # Mac/Linux
   venv\Scripts\activate    # Windows
3. pip install -r requirements.txt
4. streamlit run app.py

IMPORTANT:
Replace model.pkl with your own trained model (using your loan_applications.csv and transactions.csv) for production-grade scoring.
