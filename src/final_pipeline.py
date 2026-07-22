"""Final reproducible pipeline for Kaggle Playground Series S6E7.

This script reproduces the best submission:
  - Features: baseline + missing indicators
  - Model: LightGBM 5-Fold CV
  - Post-processing: class offset calibration

Usage:
    source .venv/Scripts/activate
    python src/final_pipeline.py

Outputs:
    - submissions/final_submission.csv
    - logs/final_pipeline_cv.json
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from config import DATA_PROCESSED, DATA_RAW, LOGS_DIR, SEED, SUBMISSIONS_DIR, TARGET_COL

warnings.filterwarnings("ignore")

DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)


def add_missing_indicators(df, num_cols, cat_cols):
    df = df.copy()
    for col in num_cols + cat_cols:
        df[f"{col}_missing"] = df[col].isnull().astype(int)
    return df


def build_preprocessor(num_cols, cat_cols):
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]), cat_cols),
        ]
    )


def build_model():
    return lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        objective="multiclass",
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )


def apply_offsets(probs, offsets):
    log_probs = np.log(np.clip(probs, 1e-12, 1.0))
    adjusted = log_probs + offsets
    exp_adj = np.exp(adjusted - adjusted.max(axis=1, keepdims=True))
    return exp_adj / exp_adj.sum(axis=1, keepdims=True)


def main():
    print("Loading data...")
    train = pd.read_csv(DATA_RAW / "train.csv")
    test = pd.read_csv(DATA_RAW / "test.csv")
    le = LabelEncoder()
    y_enc = le.fit_transform(train[TARGET_COL])

    num_cols = [
        "sleep_duration", "heart_rate", "bmi", "calorie_expenditure",
        "step_count", "exercise_duration", "water_intake",
    ]
    cat_cols = [
        "diet_type", "stress_level", "sleep_quality",
        "physical_activity_level", "smoking_alcohol", "gender",
    ]

    train = add_missing_indicators(train, num_cols, cat_cols)
    test = add_missing_indicators(test, num_cols, cat_cols)
    mi_cols = [c for c in train.columns if c.endswith("_missing")]
    feature_cols = num_cols + mi_cols + cat_cols

    X = train[feature_cols]
    X_test = test[feature_cols]

    print(f"\nTraining LightGBM 5-Fold CV with {len(feature_cols)} features...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_preds = np.zeros((len(X), len(le.classes_)), dtype=np.float64)
    test_preds = np.zeros((len(X_test), len(le.classes_)), dtype=np.float64)
    fold_scores = []

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y_enc), 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y_enc[tr_idx], y_enc[val_idx]

        preprocessor = build_preprocessor(num_cols + mi_cols, cat_cols)
        X_tr_proc = preprocessor.fit_transform(X_tr)
        X_val_proc = preprocessor.transform(X_val)
        X_test_proc = preprocessor.transform(X_test)

        model = build_model()
        model.fit(X_tr_proc, y_tr)

        val_proba = model.predict_proba(X_val_proc)
        oof_preds[val_idx] = val_proba
        test_preds += model.predict_proba(X_test_proc) / cv.n_splits

        fold_scores.append(balanced_accuracy_score(y_val, np.argmax(val_proba, axis=1)))
        print(f"  Fold {fold}: {fold_scores[-1]:.5f}")

    base_pred = np.argmax(oof_preds, axis=1)
    base_cv = balanced_accuracy_score(y_enc, base_pred)
    base_per_class = recall_score(y_enc, base_pred, average=None, labels=np.arange(len(le.classes_)))
    print(f"\nBase CV Balanced Accuracy: {base_cv:.5f}")
    print(f"Base per-class recall: {base_per_class.round(5).tolist()}")

    # Threshold calibration
    def obj(offsets):
        adj = apply_offsets(oof_preds, offsets)
        return -balanced_accuracy_score(y_enc, np.argmax(adj, axis=1))

    result = minimize(obj, x0=np.zeros(len(le.classes_)), method="Powell", options={"maxiter": 500})
    best_offsets = result.x - result.x.mean()
    adj_oof = apply_offsets(oof_preds, best_offsets)
    tuned_pred = np.argmax(adj_oof, axis=1)
    tuned_cv = balanced_accuracy_score(y_enc, tuned_pred)
    tuned_per_class = recall_score(y_enc, tuned_pred, average=None, labels=np.arange(len(le.classes_)))
    print(f"\nTuned CV Balanced Accuracy: {tuned_cv:.5f}")
    print(f"Tuned per-class recall: {tuned_per_class.round(5).tolist()}")
    print(f"Optimal offsets: {dict(zip(le.classes_, best_offsets.round(5).tolist()))}")

    # Save artifacts
    np.save(DATA_PROCESSED / "final_oof_preds.npy", oof_preds)
    np.save(DATA_PROCESSED / "final_test_preds.npy", test_preds)

    with open(LOGS_DIR / "final_pipeline_cv.json", "w") as f:
        json.dump({
            "base_cv": round(base_cv, 6),
            "base_per_class_recall": base_per_class.round(6).tolist(),
            "tuned_cv": round(tuned_cv, 6),
            "tuned_per_class_recall": tuned_per_class.round(6).tolist(),
            "offsets": best_offsets.round(6).tolist(),
            "fold_scores": [round(s, 6) for s in fold_scores],
        }, f, indent=2)

    # Generate submission
    adj_test = apply_offsets(test_preds, best_offsets)
    submission = pd.DataFrame({
        "id": test["id"],
        TARGET_COL: le.inverse_transform(np.argmax(adj_test, axis=1)),
    })
    submission_path = SUBMISSIONS_DIR / "final_submission.csv"
    submission.to_csv(submission_path, index=False)
    print(f"\nFinal submission saved to: {submission_path}")
    print(submission.head())


if __name__ == "__main__":
    main()
