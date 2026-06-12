"""
model.py  –  Train & persist the churn prediction model.
Run once before starting the API:  python model.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# ── Synthetic dataset ────────────────────────────────────────────────────────
def generate_dataset(n: int = 5_000) -> pd.DataFrame:
    tenure          = np.random.randint(1, 72, n)               # 1–72 months
    monthly_bill    = np.round(np.random.uniform(19.99, 299.99, n), 2)
    support_tickets = np.random.poisson(lam=2, size=n)          # avg 2/month
    usage_frequency = np.random.randint(0, 31, n)               # days/month

    # Churn probability driven by business logic
    churn_score = (
        -0.04 * tenure
        - 0.002 * monthly_bill
        +  0.15 * support_tickets
        -  0.06 * usage_frequency
        +  np.random.normal(0, 0.5, n)   # noise
    )
    churn_prob  = 1 / (1 + np.exp(-churn_score))
    will_churn  = (churn_prob > 0.50).astype(int)

    return pd.DataFrame({
        "tenure_months":   tenure,
        "monthly_bill":    monthly_bill,
        "support_tickets": support_tickets,
        "usage_frequency": usage_frequency,
        "will_churn":      will_churn,
    })


# ── Train ────────────────────────────────────────────────────────────────────
def train():
    print("Generating synthetic dataset …")
    df = generate_dataset()
    print(f"  Rows: {len(df):,}  |  Churn rate: {df.will_churn.mean():.1%}")

    X = df.drop(columns=["will_churn"])
    y = df["will_churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=4,
            subsample=0.85,
            random_state=RANDOM_STATE,
        )),
    ])

    print("\nTraining Gradient Boosting Classifier …")
    pipeline.fit(X_train, y_train)

    # ── Evaluation ───────────────────────────────────────────────────────────
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print("\n" + "="*52)
    print("  MODEL EVALUATION REPORT")
    print("="*52)
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))
    print(f"  ROC-AUC Score : {roc_auc_score(y_test, y_proba):.4f}")
    print("\n  Confusion Matrix (rows=Actual, cols=Predicted):")
    cm = confusion_matrix(y_test, y_pred)
    print(f"    TN={cm[0,0]:4d}  FP={cm[0,1]:4d}")
    print(f"    FN={cm[1,0]:4d}  TP={cm[1,1]:4d}")
    print("="*52)

    # ── Persist ──────────────────────────────────────────────────────────────
    artifact_path = "churn_model.pkl"
    joblib.dump(pipeline, artifact_path)
    print(f"\n  Model saved → {artifact_path}")
    return artifact_path


if __name__ == "__main__":
    train()
