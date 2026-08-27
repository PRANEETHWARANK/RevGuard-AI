"""
RevGuard AI - Risk Scoring Models
Trains two machine learning models:
1. Fraud Risk Model -> outputs fraud_probability (0-1)
2. Recovery Probability Model -> outputs recovery_probability (0-1)
Evaluates strictly on held-out test set and exports evaluation metrics.
"""

import os
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

FEATURE_COLS_NUMERIC = [
    "amount",
    "account_age_days",
    "prior_successful_payments",
    "prior_recoveries",
    "device_new",
    "location_new",
    "transaction_velocity",
    "amount_vs_avg_ratio"
]

FEATURE_COLS_CATEGORICAL = [
    "failure_reason"
]

ALL_FEATURE_COLS = FEATURE_COLS_NUMERIC + FEATURE_COLS_CATEGORICAL

def build_preprocessing_pipeline() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FEATURE_COLS_NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATURE_COLS_CATEGORICAL)
        ]
    )

def train_fraud_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """
    Trains a calibrated Gradient Boosting classifier for fraud detection.
    """
    preprocessor = build_preprocessing_pipeline()
    base_clf = GradientBoostingClassifier(
        n_estimators=120,
        learning_rate=0.08,
        max_depth=4,
        random_state=42,
        subsample=0.85
    )
    
    # We calibrate probabilities via sigmoid/isotonic
    calibrated_clf = CalibratedClassifierCV(estimator=base_clf, method="sigmoid", cv=3)
    
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", calibrated_clf)
    ])
    
    pipeline.fit(X_train[ALL_FEATURE_COLS], y_train)
    return pipeline

def train_recovery_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """
    Trains a calibrated Gradient Boosting classifier for recovery probability estimation.
    """
    preprocessor = build_preprocessing_pipeline()
    base_clf = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.08,
        max_depth=3,
        random_state=42,
        subsample=0.85
    )
    
    calibrated_clf = CalibratedClassifierCV(estimator=base_clf, method="sigmoid", cv=3)
    
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", calibrated_clf)
    ])
    
    pipeline.fit(X_train[ALL_FEATURE_COLS], y_train)
    return pipeline

def evaluate_classifier(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5) -> Dict[str, float]:
    """
    Evaluates classifier on held-out test data and computes precision, recall, F1, PR-AUC, ROC-AUC, FPR.
    """
    probs = pipeline.predict_proba(X_test[ALL_FEATURE_COLS])[:, 1]
    preds = (probs >= threshold).astype(int)

    precision = float(precision_score(y_test, preds, zero_division=0))
    recall = float(recall_score(y_test, preds, zero_division=0))
    f1 = float(f1_score(y_test, preds, zero_division=0))
    pr_auc = float(average_precision_score(y_test, probs))
    roc_auc = float(roc_auc_score(y_test, probs))

    cm = confusion_matrix(y_test, preds)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    else:
        tn, fp, fn, tp = 0, 0, 0, 0
        fpr = 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "false_positive_rate": fpr,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "threshold": threshold
    }

class RiskScorer:
    """
    Wrapper for inference on single transactions or batches.
    """
    def __init__(self, fraud_pipeline: Pipeline, recovery_pipeline: Pipeline):
        self.fraud_pipeline = fraud_pipeline
        self.recovery_pipeline = recovery_pipeline

    @classmethod
    def load(cls, models_dir: str = "models") -> "RiskScorer":
        fraud_path = os.path.join(models_dir, "fraud_model.joblib")
        rec_path = os.path.join(models_dir, "recovery_model.joblib")
        fraud_pipeline = joblib.load(fraud_path)
        recovery_pipeline = joblib.load(rec_path)
        return cls(fraud_pipeline, recovery_pipeline)

    def score_single(self, record: Dict[str, Any]) -> Tuple[float, float]:
        df = pd.DataFrame([record])
        fraud_prob = float(self.fraud_pipeline.predict_proba(df[ALL_FEATURE_COLS])[0, 1])
        rec_prob = float(self.recovery_pipeline.predict_proba(df[ALL_FEATURE_COLS])[0, 1])
        return fraud_prob, rec_prob

    def score_batch(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        fraud_probs = self.fraud_pipeline.predict_proba(df[ALL_FEATURE_COLS])[:, 1]
        rec_probs = self.recovery_pipeline.predict_proba(df[ALL_FEATURE_COLS])[:, 1]
        return fraud_probs, rec_probs

def train_and_evaluate_models(data_dir: str = "data", models_dir: str = "models") -> Dict[str, Any]:
    os.makedirs(models_dir, exist_ok=True)
    
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
    
    # 1. Train Fraud Risk Model
    print("Training Fraud Risk Model...")
    fraud_pipeline = train_fraud_model(train_df, train_df["actual_fraud"])
    
    # 2. Train Recovery Probability Model
    print("Training Recovery Probability Model...")
    recovery_pipeline = train_recovery_model(train_df, train_df["actual_recoverable"])

    # 3. Evaluate strictly on held-out test set
    fraud_metrics = evaluate_classifier(fraud_pipeline, test_df, test_df["actual_fraud"], threshold=0.5)
    recovery_metrics = evaluate_classifier(recovery_pipeline, test_df, test_df["actual_recoverable"], threshold=0.5)

    # 4. Save models
    joblib.dump(fraud_pipeline, os.path.join(models_dir, "fraud_model.joblib"))
    joblib.dump(recovery_pipeline, os.path.join(models_dir, "recovery_model.joblib"))

    results = {
        "fraud_model": fraud_metrics,
        "recovery_model": recovery_metrics
    }

    print("\n" + "="*50)
    print("HELD-OUT TEST SET EVALUATION METRICS")
    print("="*50)
    print(f"--- Fraud Risk Model ---")
    print(f"  Precision:           {fraud_metrics['precision']:.4f}")
    print(f"  Recall:              {fraud_metrics['recall']:.4f}")
    print(f"  F1 Score:            {fraud_metrics['f1']:.4f}")
    print(f"  PR-AUC:              {fraud_metrics['pr_auc']:.4f}")
    print(f"  ROC-AUC:             {fraud_metrics['roc_auc']:.4f}")
    print(f"  False Positive Rate: {fraud_metrics['false_positive_rate']:.4f} (FP={fraud_metrics['false_positives']}, TN={fraud_metrics['true_negatives']})")
    
    print(f"\n--- Recovery Probability Model ---")
    print(f"  Precision:           {recovery_metrics['precision']:.4f}")
    print(f"  Recall:              {recovery_metrics['recall']:.4f}")
    print(f"  F1 Score:            {recovery_metrics['f1']:.4f}")
    print(f"  PR-AUC:              {recovery_metrics['pr_auc']:.4f}")
    print(f"  ROC-AUC:             {recovery_metrics['roc_auc']:.4f}")
    print("="*50 + "\n")

    return results

if __name__ == "__main__":
    train_and_evaluate_models()
