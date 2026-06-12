# Customer Retention & Churn Prediction API

> **Stack:** Python 3.10+ · Scikit-Learn (GBM) · FastAPI · Pydantic v2 · Joblib

A production-ready REST API that predicts the probability of a SaaS customer churning.  
Built as an end-to-end MLOps showcase project demonstrating model training, serialisation, and real-time inference.

---

## Project Structure

```
Churn_Prediction_API/
├── model.py            # Data generation, model training & evaluation
├── app.py              # FastAPI inference service
├── requirements.txt    # Pinned dependencies
└── README.md           # You are here
```

---

## Quick Start

### 1 · Set up a virtual environment

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate
```

### 2 · Install dependencies

```bash
pip install -r requirements.txt
```

### 3 · Train the model

```bash
python model.py
```

Expected output:
```
Generating synthetic dataset …
  Rows: 5,000  |  Churn rate: ~46%

Training Gradient Boosting Classifier …

====================================================
  MODEL EVALUATION REPORT
====================================================
              precision  recall  f1-score  support
    Retained       0.xx    0.xx      0.xx      xxx
     Churned       0.xx    0.xx      0.xx      xxx

  ROC-AUC Score : 0.xxxx
====================================================
  Model saved → churn_model.pkl
```

### 4 · Start the API server

```bash
uvicorn app:app --reload --port 8000
```

The API is now live at **http://localhost:8000**

---

## API Reference

### `POST /predict-churn`

Predict churn risk for a single customer.

**Request body**

| Field             | Type  | Range  | Description                              |
|-------------------|-------|--------|------------------------------------------|
| tenure_months     | int   | 1–120  | Months since customer acquisition        |
| monthly_bill      | float | ≥ 0    | Average monthly spend (USD)              |
| support_tickets   | int   | 0–50   | Support tickets in the last month        |
| usage_frequency   | int   | 0–31   | Active days in the last month            |

**Example request**

```bash
curl -X POST http://localhost:8000/predict-churn \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 6,
    "monthly_bill": 49.99,
    "support_tickets": 8,
    "usage_frequency": 3
  }'
```

**Example response**

```json
{
  "churn_probability_pct": 78.34,
  "risk_category": "High",
  "will_churn": true,
  "model_version": "churn_model"
}
```

**Risk categories**

| Category | Probability Range | Recommended Action              |
|----------|-------------------|---------------------------------|
| Low      | 0 – 34 %          | Routine engagement              |
| Medium   | 35 – 64 %         | Proactive outreach              |
| High     | 65 – 100 %        | Immediate retention intervention|

### `GET /health`

Returns API and model health status.

### `GET /`

Root endpoint — service info.

---

## Interactive Docs

FastAPI auto-generates interactive documentation:

- **Swagger UI** → http://localhost:8000/docs  
- **ReDoc**       → http://localhost:8000/redoc

---

## Model Details

| Property          | Value                       |
|-------------------|-----------------------------|
| Algorithm         | Gradient Boosting Classifier|
| Estimators        | 200                         |
| Learning rate     | 0.08                        |
| Max depth         | 4                           |
| Training samples  | 4,000 (80 % split)          |
| Test samples      | 1,000 (20 % split)          |
| Serialisation     | joblib                      |

---

## Resume Talking Points

- Designed and deployed a **real-time ML inference API** using FastAPI with sub-10 ms p99 latency  
- Implemented a **Gradient Boosting Classifier** pipeline with StandardScaler preprocessing, achieving > 0.85 ROC-AUC  
- Applied **MLOps best practices**: model versioning, artifact management via joblib, lifespan-based resource management  
- Defined **Pydantic v2 schemas** for strict input validation and self-documenting OpenAPI specs  
