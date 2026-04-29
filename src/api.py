import sys
import os

# Ensure project root is on the path when run via `uvicorn src.api:app`
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Literal, Optional
import pandas as pd
import xgboost as xgb
from src.data_loader import preprocess_data

app = FastAPI(title="Credit Risk Scoring API")

# Load model using absolute path so it works regardless of working directory
_model_path = os.path.join(PROJECT_ROOT, 'models', 'xgb_model.json')
model = xgb.XGBClassifier()
model.load_model(_model_path)

# Feature columns expected by the model (set at startup)
FEATURE_COLS = model.get_booster().feature_names


class LoanData(BaseModel):
    person_age: float
    person_gender: Literal['male', 'female'] = 'male'
    person_education: Literal['High School', 'Associate', 'Bachelor', 'Master', 'Doctorate'] = 'Bachelor'
    person_income: float
    person_emp_exp: float
    person_home_ownership: Literal['RENT', 'OWN', 'MORTGAGE', 'OTHER']
    loan_amnt: float
    loan_intent: Literal['PERSONAL', 'EDUCATION', 'MEDICAL', 'VENTURE', 'HOMEIMPROVEMENT', 'DEBTCONSOLIDATION']
    loan_int_rate: float
    loan_percent_income: float
    cb_person_cred_hist_length: float
    credit_score: float
    previous_loan_defaults_on_file: Literal['Yes', 'No']


@app.post("/predict")
def predict_loan_risk(data: LoanData):
    try:
        # Build raw row — add dummy loan_status so preprocess_data can run unchanged
        row = data.model_dump()
        row['loan_status'] = 0
        df_raw = pd.DataFrame([row])

        # Apply the exact same preprocessing pipeline used during training
        df_processed = preprocess_data(df_raw).drop(columns=['loan_status'])

        # Align columns: add any missing one-hot columns as 0, keep model order
        for col in FEATURE_COLS:
            if col not in df_processed.columns:
                df_processed[col] = 0
        df_processed = df_processed[FEATURE_COLS]

        proba = model.predict_proba(df_processed)[0][1]
        decision = "Approve" if proba < 0.5 else "Deny"

        return {
            "risk_score": round(float(proba), 4),
            "decision": decision,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "healthy", "model": "XGBoost"}