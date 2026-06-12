"""
app.py  –  FastAPI service for real-time churn prediction.
Start the server:  uvicorn app:app --reload --port 8000
"""
from __future__ import annotations

import os
from pathlib import Path
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

MODEL_PATH = Path(os.getenv("MODEL_PATH", "churn_model.pkl"))

# ── Shared state ──────────────────────────────────────────────────────────────
model_store: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model artifact on startup, release on shutdown."""
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model artifact not found at '{MODEL_PATH}'. "
            "Run  python model.py  first."
        )
    model_store["pipeline"] = joblib.load(MODEL_PATH)
    print(f"[startup] Model loaded from {MODEL_PATH}")
    yield
    model_store.clear()
    print("[shutdown] Model released.")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "Predicts the probability that a SaaS customer will churn, "
        "powered by a Gradient Boosting Classifier."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class CustomerFeatures(BaseModel):
    tenure_months: int   = Field(..., ge=1,  le=120, example=14,
                                  description="How long the customer has been active (months).")
    monthly_bill: float  = Field(..., ge=0,          example=89.99,
                                  description="Average monthly spend in USD.")
    support_tickets: int = Field(..., ge=0,  le=50,  example=5,
                                  description="Number of support tickets raised in the last month.")
    usage_frequency: int = Field(..., ge=0,  le=31,  example=8,
                                  description="Number of days the product was used in the last month.")

    @field_validator("monthly_bill")
    @classmethod
    def round_bill(cls, v: float) -> float:
        return round(v, 2)


class ChurnPrediction(BaseModel):
    churn_probability_pct: float = Field(..., description="Churn probability as a percentage (0–100).")
    risk_category: str           = Field(..., description="Risk tier: Low | Medium | High.")
    will_churn: bool             = Field(..., description="Binary churn flag (threshold 0.50).")
    model_version: str           = Field(..., description="Model artifact identifier.")


# ── Helpers ───────────────────────────────────────────────────────────────────
FEATURE_COLS = ["tenure_months", "monthly_bill", "support_tickets", "usage_frequency"]

def _risk_category(prob: float) -> str:
    if prob < 0.35:
        return "Low"
    if prob < 0.65:
        return "Medium"
    return "High"


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "service": "Churn Prediction API", "version": "1.0.0"}


@app.get("/health", tags=["Health"])
def health():
    model_loaded = "pipeline" in model_store
    return {"status": "healthy" if model_loaded else "degraded", "model_loaded": model_loaded}


@app.post("/predict-churn", response_model=ChurnPrediction, tags=["Prediction"])
def predict_churn(customer: CustomerFeatures):
    """
    Accepts customer feature data and returns:
    - **churn_probability_pct**: 0–100 % likelihood of churn
    - **risk_category**: Low / Medium / High
    - **will_churn**: binary prediction (threshold = 0.50)
    """
    pipeline = model_store.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    row = pd.DataFrame([customer.model_dump()])[FEATURE_COLS]
    prob       = float(pipeline.predict_proba(row)[0, 1])
    prob_pct   = round(prob * 100, 2)

    return ChurnPrediction(
        churn_probability_pct=prob_pct,
        risk_category=_risk_category(prob),
        will_churn=prob >= 0.50,
        model_version=MODEL_PATH.stem,
    )
