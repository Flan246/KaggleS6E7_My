"""Phase 2: Optuna hyperparameter tuning for LightGBM on S6E7.

Usage:
    source .venv/Scripts/activate
    python src/p2_optuna.py

Outputs:
    - logs/p2_optuna_best_params.json
    - data/processed/p2_tuned_oof_preds.npy
    - data/processed/p2_tuned_test_preds.npy
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from config import DATA_PROCESSED, DATA_RAW, LOGS_DIR, REPORTS_DIR, SEED, TARGET_COL

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    train = pd.read_csv(DATA_RAW / "train.csv")
    test = pd.read_csv(DATA_RAW / "test.csv")
    return train, test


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


def objective(trial, X, y_enc, num_cols, cat_cols):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 500, 2000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 20, 150),
        "max_depth": trial.suggest_int("max_depth", 4, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 500),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "objective": "multiclass",
        "class_weight": "balanced",
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }

    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_proc = preprocessor.fit_transform(X)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scores = []
    for tr_idx, val_idx in cv.split(X_proc, y_enc):
        model = lgb.LGBMClassifier(**params)
        model.fit(X_proc[tr_idx], y_enc[tr_idx])
        val_pred = model.predict(X_proc[val_idx])
        scores.append(balanced_accuracy_score(y_enc[val_idx], val_pred))
    return np.mean(scores)


def run_full_cv(X, y_enc, num_cols, cat_cols, params, n_splits=5):
    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_proc = preprocessor.fit_transform(X)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof_preds = np.zeros((len(X), len(np.unique(y_enc))), dtype=np.float64)
    fold_scores = []
    for tr_idx, val_idx in cv.split(X_proc, y_enc):
        model = lgb.LGBMClassifier(**params)
        model.fit(X_proc[tr_idx], y_enc[tr_idx])
        val_proba = model.predict_proba(X_proc[val_idx])
        oof_preds[val_idx] = val_proba
        fold_scores.append(balanced_accuracy_score(y_enc[val_idx], np.argmax(val_proba, axis=1)))
    oof_pred = np.argmax(oof_preds, axis=1)
    overall = balanced_accuracy_score(y_enc, oof_pred)
    per_class = recall_score(y_enc, oof_pred, average=None, labels=np.arange(len(np.unique(y_enc))))
    return overall, per_class, oof_preds, fold_scores, preprocessor


def main():
    print("Loading data...")
    train, test = load_data()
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

    print(f"Feature set: {len(feature_cols)} features")
    print("Starting Optuna tuning with 30 trials (3-fold CV each)...")

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(
        lambda trial: objective(trial, X, y_enc, num_cols + mi_cols, cat_cols),
        n_trials=30,
        show_progress_bar=True,
    )

    best_params = study.best_params
    best_params.update({
        "objective": "multiclass",
        "class_weight": "balanced",
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    })
    print(f"\nBest params: {best_params}")
    print(f"Best 3-fold CV: {study.best_value:.5f}")

    # Save best params
    with open(LOGS_DIR / "p2_optuna_best_params.json", "w") as f:
        json.dump({"best_params": best_params, "best_3fold_cv": study.best_value}, f, indent=2)

    # Run full 5-fold CV with best params
    print("\nRunning full 5-fold CV with best params...")
    overall, per_class, oof_preds, fold_scores, preprocessor = run_full_cv(
        X, y_enc, num_cols + mi_cols, cat_cols, best_params, n_splits=5
    )
    print(f"Full 5-fold CV: {overall:.5f}")
    print(f"Per-class recall: {per_class.round(5).tolist()}")
    print(f"Fold scores: {[round(s, 5) for s in fold_scores]}")

    # Test predictions
    X_test_proc = preprocessor.transform(X_test)
    model = lgb.LGBMClassifier(**best_params)
    model.fit(preprocessor.fit_transform(X), y_enc)
    test_preds = model.predict_proba(X_test_proc)

    np.save(DATA_PROCESSED / "p2_tuned_oof_preds.npy", oof_preds)
    np.save(DATA_PROCESSED / "p2_tuned_test_preds.npy", test_preds)

    # Report
    lines = ["# Phase 2 Optuna 调参报告\n"]
    lines.append(f"- **Best 3-fold CV**: {study.best_value:.5f}")
    lines.append(f"- **Full 5-fold CV**: {overall:.5f}")
    lines.append(f"- **Per-class recall**: {dict(zip(le.classes_, per_class.round(5).tolist()))}")
    lines.append(f"- **Fold scores**: {[round(s, 5) for s in fold_scores]}\n")
    lines.append("## Best Parameters\n")
    lines.append("```json")
    lines.append(json.dumps(best_params, indent=2))
    lines.append("```\n")
    baseline_cv = 0.94913
    lines.append(f"- **vs P0 best delta**: {overall - baseline_cv:+.5f}\n")
    lines.append("下一步：进入 P3 阈值优化 / 概率校准。")
    (REPORTS_DIR / "p2_optuna.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nReport saved to reports/p2_optuna.md")


if __name__ == "__main__":
    main()
