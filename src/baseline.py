"""Phase 1 baseline for Kaggle Playground Series S6E7.

Usage:
    source .venv/Scripts/activate
    python src/baseline.py

Outputs:
    - submissions/baseline.csv
    - logs/baseline_cv_scores.json
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from config import DATA_PROCESSED, DATA_RAW, LOGS_DIR, SEED, SUBMISSIONS_DIR, TARGET_COL

warnings.filterwarnings("ignore")

SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


def preprocess(train_df, test_df):
    """Prepare features and target."""
    y = train_df[TARGET_COL]
    X = train_df.drop(columns=[TARGET_COL, "id"])
    X_test = test_df.drop(columns=["id"])

    # Align columns
    for col in X.columns:
        if col not in X_test.columns:
            X_test[col] = np.nan
    X_test = X_test[X.columns]

    return X, y, X_test


def build_pipeline(num_cols, cat_cols):
    """Build a preprocessing + LightGBM pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]), cat_cols),
        ]
    )

    model = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        objective="multiclass",
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])
    return pipeline


def main():
    print("Loading data...")
    train_df = pd.read_csv(DATA_RAW / "train.csv")
    test_df = pd.read_csv(DATA_RAW / "test.csv")

    X, y, X_test = preprocess(train_df, test_df)

    # Encode target
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Identify column types
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    print(f"Numeric cols ({len(num_cols)}): {num_cols}")
    print(f"Categorical cols ({len(cat_cols)}): {cat_cols}")
    print(f"Classes: {le.classes_}")

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_preds = np.zeros((len(X), len(le.classes_)), dtype=np.float32)
    test_preds = np.zeros((len(X_test), len(le.classes_)), dtype=np.float32)
    fold_scores = []

    print("\nTraining 5-fold CV...")
    for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y_enc), 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y_enc[tr_idx], y_enc[val_idx]

        pipeline = build_pipeline(num_cols, cat_cols)
        pipeline.fit(X_tr, y_tr)

        val_pred_proba = pipeline.predict_proba(X_val)
        oof_preds[val_idx] = val_pred_proba

        val_pred = np.argmax(val_pred_proba, axis=1)
        score = balanced_accuracy_score(y_val, val_pred)
        fold_scores.append(score)
        print(f"  Fold {fold}: Balanced Accuracy = {score:.5f}")

        test_preds += pipeline.predict_proba(X_test) / cv.n_splits

    # Overall CV score
    oof_pred = np.argmax(oof_preds, axis=1)
    cv_score = balanced_accuracy_score(y_enc, oof_pred)
    print(f"\nOverall CV Balanced Accuracy: {cv_score:.5f}")
    print(f"Fold scores: {[round(s, 5) for s in fold_scores]}")

    # Save CV scores
    scores = {
        "cv_balanced_accuracy": round(cv_score, 6),
        "fold_scores": [round(s, 6) for s in fold_scores],
        "metric": "balanced_accuracy",
    }
    with open(LOGS_DIR / "baseline_cv_scores.json", "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)

    # Generate submission
    test_pred_labels = le.inverse_transform(np.argmax(test_preds, axis=1))
    submission = pd.DataFrame({
        "id": test_df["id"],
        TARGET_COL: test_pred_labels,
    })
    submission_path = SUBMISSIONS_DIR / "baseline.csv"
    submission.to_csv(submission_path, index=False)
    print(f"\nSubmission saved to: {submission_path}")
    print(submission.head())


if __name__ == "__main__":
    main()
