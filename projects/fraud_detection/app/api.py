"""Small local API for scoring one PaySim transaction at a time."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.joblib"

app = FastAPI(
    title="Fraud risk demo API",
    description="Returns a model score to help prioritize transaction review.",
    version="1.0.0",
)


class Transaction(BaseModel):
    """The transaction fields used by the tabular model."""

    step: int = Field(ge=1)
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(ge=0)
    oldbalanceOrg: float = Field(ge=0)
    newbalanceOrig: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0)
    newbalanceDest: float = Field(ge=0)


@lru_cache(maxsize=1)
def load_model_bundle():
    """Load the model once, when the first prediction is requested."""
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Model file is missing. Run the save-model cell in notebook 04 first.",
        )
    return joblib.load(MODEL_PATH)


@app.get("/")
def home():
    return {
        "message": "Fraud risk demo API",
        "docs": "/docs",
        "model_ready": MODEL_PATH.exists(),
    }


@app.get("/health")
def health():
    return {"status": "ready" if MODEL_PATH.exists() else "model_missing"}


@app.post("/predict")
def predict(transaction: Transaction, threshold: float = 0.5):
    """Return a score and whether it meets the caller's review threshold."""
    if not 0 <= threshold <= 1:
        raise HTTPException(status_code=422, detail="threshold must be between 0 and 1")

    bundle = load_model_bundle()
    values = transaction.model_dump()
    transaction_type = values.pop("type")
    for category in ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"):
        values[f"type_{category}"] = int(transaction_type == category)

    features = pd.DataFrame([values]).reindex(
        columns=bundle["feature_columns"], fill_value=0
    )
    fraud_score = float(bundle["model"].predict_proba(features)[0, 1])
    flagged = fraud_score >= threshold

    return {
        "fraud_score": round(fraud_score, 6),
        "review_threshold": threshold,
        "flagged_for_review": flagged,
        "message": "Meets review threshold" if flagged else "Below review threshold",
    }
