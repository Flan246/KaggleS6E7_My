"""Phase 1: Multi-model ensemble for S6E7.

Trains LightGBM, XGBoost, CatBoost on the best feature set (+missing indicators),
analyzes diversity, and builds ensemble predictions.

Usage:
    source .venv/Scripts/activate
    python src/p1_ensemble.py
"""
import json
import warnings
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from config import DATA_PROCESSED, DATA_RAW, LOGS_DIR, REPORTS_DIR, SEED, SUBMISSIONS_DIR, TARGET_COL

warnings.filterwarnings("ignore")

DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)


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


def get_models():
    return {
        "lgb": lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.05,
            num_leaves=31,
            objective="multiclass",
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        ),
        "xgb": xgb.XGBClassifier(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=6,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=SEED,
            n_jobs=-1,
            verbosity=0,
        ),
        "catboost": cb.CatBoostClassifier(
            iterations=1000,
            learning_rate=0.05,
            depth=6,
            loss_function="MultiClass",
            random_seed=SEED,
            verbose=False,
            thread_count=-1,
        ),
    }


def cross_validate_model(name, model, X, y_enc, num_cols, cat_cols, n_splits=5):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof_preds = np.zeros((len(X), len(np.unique(y_enc))), dtype=np.float64)
    test_preds = None
    fold_scores = []

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y_enc), 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y_enc[tr_idx], y_enc[val_idx]

        preprocessor = build_preprocessor(num_cols, cat_cols)
        X_tr_proc = preprocessor.fit_transform(X_tr)
        X_val_proc = preprocessor.transform(X_val)

        if name == "catboost":
            model.fit(X_tr_proc, y_tr)
        else:
            model.fit(X_tr_proc, y_tr)

        val_proba = model.predict_proba(X_val_proc)
        oof_preds[val_idx] = val_proba
        fold_scores.append(balanced_accuracy_score(y_val, np.argmax(val_proba, axis=1)))
        print(f"  {name} fold {fold}: {fold_scores[-1]:.5f}")

    return oof_preds, fold_scores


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

    print(f"\nFeature set (+missing indicators): {len(feature_cols)} features")

    # Train each model
    models = get_models()
    oof_dict = {}
    test_dict = {}
    model_results = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        oof_preds, fold_scores = cross_validate_model(name, model, X, y_enc, num_cols + mi_cols, cat_cols)
        oof_pred = np.argmax(oof_preds, axis=1)
        cv_score = balanced_accuracy_score(y_enc, oof_pred)
        per_class = recall_score(y_enc, oof_pred, average=None, labels=np.arange(len(le.classes_)))
        model_results[name] = {
            "cv": round(cv_score, 6),
            "per_class_recall": per_class.round(6).tolist(),
            "fold_scores": [round(s, 6) for s in fold_scores],
        }
        oof_dict[name] = oof_preds
        print(f"{name} CV: {cv_score:.5f}, per-class: {per_class.round(4).tolist()}")

        # Test predictions
        preprocessor = build_preprocessor(num_cols + mi_cols, cat_cols)
        X_proc = preprocessor.fit_transform(X)
        X_test_proc = preprocessor.transform(X_test)
        model_clone = model.__class__(**model.get_params())
        model_clone.fit(X_proc, y_enc)
        test_dict[name] = model_clone.predict_proba(X_test_proc)

    # Save individual model predictions
    for name in models:
        np.save(DATA_PROCESSED / f"p1_{name}_oof.npy", oof_dict[name])
        np.save(DATA_PROCESSED / f"p1_{name}_test.npy", test_dict[name])

    # Diversity analysis: correlation of OOF class predictions
    print("\nDiversity analysis (correlation of predicted labels):")
    pred_labels = {name: np.argmax(oof_dict[name], axis=1) for name in models}
    corr_df = pd.DataFrame(pred_labels).corr()
    print(corr_df)

    # Ensembles
    print("\nBuilding ensembles...")
    ensemble_results = []

    # Simple average
    avg_oof = np.mean(list(oof_dict.values()), axis=0)
    avg_test = np.mean(list(test_dict.values()), axis=0)
    avg_pred = np.argmax(avg_oof, axis=1)
    avg_score = balanced_accuracy_score(y_enc, avg_pred)
    avg_per_class = recall_score(y_enc, avg_pred, average=None, labels=np.arange(len(le.classes_)))
    ensemble_results.append({
        "name": "avg_ensemble",
        "cv": round(avg_score, 6),
        "per_class_recall": avg_per_class.round(6).tolist(),
    })
    print(f"Average ensemble CV: {avg_score:.5f}, per-class: {avg_per_class.round(4).tolist()}")

    # Weighted average by CV score
    weights = {name: model_results[name]["cv"] for name in models}
    total_w = sum(weights.values())
    weighted_oof = sum(weights[name] / total_w * oof_dict[name] for name in models)
    weighted_test = sum(weights[name] / total_w * test_dict[name] for name in models)
    weighted_pred = np.argmax(weighted_oof, axis=1)
    weighted_score = balanced_accuracy_score(y_enc, weighted_pred)
    weighted_per_class = recall_score(y_enc, weighted_pred, average=None, labels=np.arange(len(le.classes_)))
    ensemble_results.append({
        "name": "weighted_ensemble",
        "cv": round(weighted_score, 6),
        "per_class_recall": weighted_per_class.round(6).tolist(),
    })
    print(f"Weighted ensemble CV: {weighted_score:.5f}, per-class: {weighted_per_class.round(4).tolist()}")

    # Stacking with LR
    meta_X = np.hstack([oof_dict[name] for name in models])
    meta_test = np.hstack([test_dict[name] for name in models])
    stack_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    stack_oof = np.zeros((len(X), len(le.classes_)))
    for tr_idx, val_idx in stack_cv.split(meta_X, y_enc):
        lr = LogisticRegression(max_iter=1000, multi_class="multinomial", random_state=SEED)
        lr.fit(meta_X[tr_idx], y_enc[tr_idx])
        stack_oof[val_idx] = lr.predict_proba(meta_X[val_idx])
    stack_pred = np.argmax(stack_oof, axis=1)
    stack_score = balanced_accuracy_score(y_enc, stack_pred)
    stack_per_class = recall_score(y_enc, stack_pred, average=None, labels=np.arange(len(le.classes_)))
    ensemble_results.append({
        "name": "stacking_lr",
        "cv": round(stack_score, 6),
        "per_class_recall": stack_per_class.round(6).tolist(),
    })
    print(f"Stacking LR CV: {stack_score:.5f}, per-class: {stack_per_class.round(4).tolist()}")

    # Select best ensemble
    best_ensemble = max(ensemble_results, key=lambda x: x["cv"])
    print(f"\nBest ensemble: {best_ensemble['name']} with CV={best_ensemble['cv']}")

    if best_ensemble["name"] == "avg_ensemble":
        best_test_preds = avg_test
    elif best_ensemble["name"] == "weighted_ensemble":
        best_test_preds = weighted_test
    else:
        # Refit stacking on full data for test predictions
        lr = LogisticRegression(max_iter=1000, multi_class="multinomial", random_state=SEED)
        lr.fit(meta_X, y_enc)
        best_test_preds = lr.predict_proba(meta_test)

    # Save submission
    submission = pd.DataFrame({
        "id": test["id"],
        TARGET_COL: le.inverse_transform(np.argmax(best_test_preds, axis=1)),
    })
    submission_path = SUBMISSIONS_DIR / "p1_ensemble.csv"
    submission.to_csv(submission_path, index=False)
    print(f"\nSubmission saved to: {submission_path}")
    print(submission.head())

    # Save logs
    with open(LOGS_DIR / "p1_ensemble.json", "w") as f:
        json.dump({
            "models": model_results,
            "ensembles": ensemble_results,
            "diversity_corr": corr_df.round(4).to_dict(),
            "best_ensemble": best_ensemble["name"],
        }, f, indent=2)

    # Report
    lines = ["# Phase 1 多模型集成报告\n"]
    lines.append("## 单模型表现\n")
    lines.append("| Model | CV | Per-class Recall | Fold Scores |")
    lines.append("| --- | --- | --- | --- |")
    for name, res in model_results.items():
        recall_str = ", ".join([f"{le.classes_[i]}:{res['per_class_recall'][i]:.3f}" for i in range(len(le.classes_))])
        lines.append(f"| {name} | {res['cv']:.5f} | {recall_str} | {[round(s, 4) for s in res['fold_scores']]} |")
    lines.append("")
    lines.append("## 模型多样性（预测标签相关性）\n")
    lines.append(corr_df.round(4).to_markdown())
    lines.append("")
    lines.append("## 集成结果\n")
    lines.append("| Ensemble | CV | Per-class Recall |")
    lines.append("| --- | --- | --- |")
    for ens in ensemble_results:
        recall_str = ", ".join([f"{le.classes_[i]}:{ens['per_class_recall'][i]:.3f}" for i in range(len(le.classes_))])
        lines.append(f"| {ens['name']} | {ens['cv']:.5f} | {recall_str} |")
    lines.append("")
    lines.append(f"**Best ensemble**: {best_ensemble['name']} CV={best_ensemble['cv']:.5f}\n")
    lines.append("下一步：进入 P2 Optuna 超参调优 或 P3 阈值优化。")
    (REPORTS_DIR / "p1_ensemble.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nReport saved to reports/p1_ensemble.md")


if __name__ == "__main__":
    main()
