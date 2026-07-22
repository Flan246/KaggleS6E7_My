"""M0-M4: Diverse model ensemble for at-risk boundary recognition.

Trains multiple heterogeneous models, analyzes orthogonality,
selectively ensembles, and calibrates thresholds.

Usage:
    source .venv/Scripts/activate
    python src/m0_m4_diverse_ensemble.py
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler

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


def build_preprocessor(num_cols, cat_cols, scaler=False):
    transformers = [
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler() if scaler else "passthrough"),
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), cat_cols),
    ]
    return ColumnTransformer(transformers=transformers)


def cross_validate(name, model, X, y_enc, num_cols, cat_cols, n_splits=5, cat_indices=None, scaler=False):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof_preds = np.zeros((len(X), len(np.unique(y_enc))), dtype=np.float64)
    fold_scores = []

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y_enc), 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y_enc[tr_idx], y_enc[val_idx]

        preprocessor = build_preprocessor(num_cols, cat_cols, scaler=scaler)
        X_tr_proc = preprocessor.fit_transform(X_tr)
        X_val_proc = preprocessor.transform(X_val)

        if name == "xgb_weighted":
            # Use sample weights focused on at-risk boundary
            classes, counts = np.unique(y_tr, return_counts=True)
            weights = len(y_tr) / (len(classes) * counts)
            sample_weight = np.array([weights[y] for y in y_tr])
            model.fit(X_tr_proc, y_tr, sample_weight=sample_weight)
        else:
            model.fit(X_tr_proc, y_tr)

        val_proba = model.predict_proba(X_val_proc)
        oof_preds[val_idx] = val_proba
        fold_scores.append(balanced_accuracy_score(y_val, np.argmax(val_proba, axis=1)))
        print(f"  {name} fold {fold}: {fold_scores[-1]:.5f}")

    oof_pred = np.argmax(oof_preds, axis=1)
    cv_score = balanced_accuracy_score(y_enc, oof_pred)
    per_class = recall_score(y_enc, oof_pred, average=None, labels=np.arange(len(np.unique(y_enc))))
    return oof_preds, cv_score, per_class, fold_scores


def get_models():
    return {
        "lgb_baseline": lgb.LGBMClassifier(
            n_estimators=1000, learning_rate=0.05, num_leaves=31,
            objective="multiclass", class_weight="balanced",
            random_state=SEED, n_jobs=-1, verbose=-1,
        ),
        "catboost": cb.CatBoostClassifier(
            iterations=500, learning_rate=0.05, depth=6,
            loss_function="MultiClass", random_seed=SEED,
            verbose=False, thread_count=-1,
        ),
        "xgb_weighted": xgb.XGBClassifier(
            n_estimators=500, learning_rate=0.05, max_depth=6,
            objective="multi:softprob", eval_metric="mlogloss",
            random_state=SEED, n_jobs=-1, verbosity=0,
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(128, 64), max_iter=200,
            early_stopping=True, random_state=SEED,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight="balanced",
            random_state=SEED, n_jobs=-1,
        ),
    }


def error_overlap(pred_a, pred_b, y_true):
    """Return fraction of errors that are shared between two models."""
    err_a = set(np.where(pred_a != y_true)[0])
    err_b = set(np.where(pred_b != y_true)[0])
    if len(err_a) == 0:
        return 0.0
    return len(err_a & err_b) / len(err_a)


def apply_offsets(probs, offsets):
    log_probs = np.log(np.clip(probs, 1e-12, 1.0))
    adjusted = log_probs + offsets
    exp_adj = np.exp(adjusted - adjusted.max(axis=1, keepdims=True))
    return exp_adj / exp_adj.sum(axis=1, keepdims=True)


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
    cat_indices = list(range(len(num_cols) + len(mi_cols), len(feature_cols)))

    models = get_models()
    results = {}
    oof_dict = {}
    test_dict = {}

    print("\n=== M0/M1: Training candidate model pool ===")
    for name, model in models.items():
        print(f"\nTraining {name}...")
        scaler = name == "mlp"
        oof_preds, cv_score, per_class, fold_scores = cross_validate(
            name, model, X, y_enc, num_cols + mi_cols, cat_cols,
            n_splits=5, cat_indices=cat_indices, scaler=scaler
        )
        oof_dict[name] = oof_preds
        results[name] = {
            "cv": round(cv_score, 6),
            "per_class_recall": per_class.round(6).tolist(),
            "fold_scores": [round(s, 6) for s in fold_scores],
        }
        print(f"{name} CV: {cv_score:.5f}, per-class: {per_class.round(4).tolist()}")

        # Test predictions
        preprocessor = build_preprocessor(num_cols + mi_cols, cat_cols, scaler=scaler)
        X_proc = preprocessor.fit_transform(X)
        X_test_proc = preprocessor.transform(X_test)
        model_clone = model.__class__(**model.get_params())
        if name == "xgb_weighted":
            classes, counts = np.unique(y_enc, return_counts=True)
            weights = len(y_enc) / (len(classes) * counts)
            sample_weight = np.array([weights[y] for y in y_enc])
            model_clone.fit(X_proc, y_enc, sample_weight=sample_weight)
        else:
            model_clone.fit(X_proc, y_enc)
        test_dict[name] = model_clone.predict_proba(X_test_proc)

    # Save predictions
    for name in models:
        np.save(DATA_PROCESSED / f"m0_{name}_oof.npy", oof_dict[name])
        np.save(DATA_PROCESSED / f"m0_{name}_test.npy", test_dict[name])

    # M2: Orthogonality analysis
    print("\n=== M2: Orthogonality analysis ===")
    pred_labels = {name: np.argmax(oof_dict[name], axis=1) for name in models}
    corr_df = pd.DataFrame(pred_labels).corr()
    print("\nPrediction label correlation:")
    print(corr_df.round(4))

    print("\nError overlap with LGB baseline:")
    overlap_results = {}
    for name in models:
        overlap = error_overlap(pred_labels[name], pred_labels["lgb_baseline"], y_enc)
        overlap_results[name] = overlap
        print(f"  {name}: {overlap:.4f}")

    # Filter models: CV >= 0.94 and error overlap < 0.95 with LGB
    selected = [
        name for name in models
        if results[name]["cv"] >= 0.94 and overlap_results[name] < 0.95
    ]
    print(f"\nSelected models for ensemble: {selected}")

    # M3: Selective ensembles
    print("\n=== M3: Selective ensembles ===")
    ensemble_results = []

    # Always include LGB baseline
    if "lgb_baseline" not in selected:
        selected.append("lgb_baseline")

    # Average ensemble of selected
    avg_oof = np.mean([oof_dict[name] for name in selected], axis=0)
    avg_pred = np.argmax(avg_oof, axis=1)
    avg_score = balanced_accuracy_score(y_enc, avg_pred)
    avg_per_class = recall_score(y_enc, avg_pred, average=None, labels=np.arange(len(le.classes_)))
    ensemble_results.append({
        "name": "avg_selected",
        "models": selected,
        "cv": round(avg_score, 6),
        "per_class_recall": avg_per_class.round(6).tolist(),
    })
    print(f"Average of selected CV: {avg_score:.5f}, per-class: {avg_per_class.round(4).tolist()}")

    # Weighted by CV / overlap
    def weight_score(name):
        return max(results[name]["cv"] - 0.9, 0) / (overlap_results[name] + 0.01)

    weights = {name: weight_score(name) for name in selected}
    total_w = sum(weights.values())
    weighted_oof = sum(weights[name] / total_w * oof_dict[name] for name in selected)
    weighted_pred = np.argmax(weighted_oof, axis=1)
    weighted_score = balanced_accuracy_score(y_enc, weighted_pred)
    weighted_per_class = recall_score(y_enc, weighted_pred, average=None, labels=np.arange(len(le.classes_)))
    ensemble_results.append({
        "name": "weighted_selected",
        "models": selected,
        "cv": round(weighted_score, 6),
        "per_class_recall": weighted_per_class.round(6).tolist(),
    })
    print(f"Weighted selected CV: {weighted_score:.5f}, per-class: {weighted_per_class.round(4).tolist()}")

    # Stacking
    meta_X = np.hstack([oof_dict[name] for name in selected])
    meta_test = np.hstack([test_dict[name] for name in selected])
    stack_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    stack_oof = np.zeros((len(X), len(le.classes_)))
    for tr_idx, val_idx in stack_cv.split(meta_X, y_enc):
        lr = LogisticRegression(max_iter=1000, random_state=SEED)
        lr.fit(meta_X[tr_idx], y_enc[tr_idx])
        stack_oof[val_idx] = lr.predict_proba(meta_X[val_idx])
    stack_pred = np.argmax(stack_oof, axis=1)
    stack_score = balanced_accuracy_score(y_enc, stack_pred)
    stack_per_class = recall_score(y_enc, stack_pred, average=None, labels=np.arange(len(le.classes_)))
    ensemble_results.append({
        "name": "stacking_selected",
        "models": selected,
        "cv": round(stack_score, 6),
        "per_class_recall": stack_per_class.round(6).tolist(),
    })
    print(f"Stacking selected CV: {stack_score:.5f}, per-class: {stack_per_class.round(4).tolist()}")

    # M4: Threshold calibration on best ensemble
    print("\n=== M4: Threshold calibration ===")
    best_ens = max(ensemble_results, key=lambda x: x["cv"])
    print(f"Best ensemble before calibration: {best_ens['name']} CV={best_ens['cv']}")

    if best_ens["name"] == "avg_selected":
        best_oof = avg_oof
        best_test = np.mean([test_dict[name] for name in selected], axis=0)
    elif best_ens["name"] == "weighted_selected":
        best_oof = weighted_oof
        best_test = sum(weights[name] / total_w * test_dict[name] for name in selected)
    else:
        # Refit stacking for test
        lr = LogisticRegression(max_iter=1000, random_state=SEED)
        lr.fit(meta_X, y_enc)
        best_oof = stack_oof
        best_test = lr.predict_proba(meta_test)

    from scipy.optimize import minimize
    def obj(offsets):
        adj = apply_offsets(best_oof, offsets)
        return -balanced_accuracy_score(y_enc, np.argmax(adj, axis=1))
    result = minimize(obj, x0=np.zeros(len(le.classes_)), method="Powell", options={"maxiter": 500})
    best_offsets = result.x - result.x.mean()
    adj_oof = apply_offsets(best_oof, best_offsets)
    tuned_score = balanced_accuracy_score(y_enc, np.argmax(adj_oof, axis=1))
    tuned_per_class = recall_score(y_enc, np.argmax(adj_oof, axis=1), average=None, labels=np.arange(len(le.classes_)))
    print(f"After threshold calibration: {tuned_score:.5f}, per-class: {tuned_per_class.round(4).tolist()}")

    adj_test = apply_offsets(best_test, best_offsets)
    submission = pd.DataFrame({
        "id": test["id"],
        TARGET_COL: le.inverse_transform(np.argmax(adj_test, axis=1)),
    })
    submission_path = SUBMISSIONS_DIR / "m4_diverse_ensemble.csv"
    submission.to_csv(submission_path, index=False)
    print(f"\nSubmission saved to: {submission_path}")
    print(submission.head())

    # Save logs
    with open(LOGS_DIR / "m0_m4_diverse_ensemble.json", "w") as f:
        json.dump({
            "models": results,
            "overlap_with_lgb": overlap_results,
            "selected_models": selected,
            "ensembles": ensemble_results,
            "best_ensemble": best_ens["name"],
            "threshold_calibration": {
                "base_cv": best_ens["cv"],
                "tuned_cv": round(tuned_score, 6),
                "offsets": best_offsets.round(6).tolist(),
            },
        }, f, indent=2)

    # Report
    lines = ["# M0-M4 多样性集成报告\n"]
    lines.append("## M1 单模型表现\n")
    lines.append("| Model | CV | Per-class Recall | Overlap with LGB |")
    lines.append("| --- | --- | --- | --- |")
    for name, res in results.items():
        recall_str = ", ".join([f"{le.classes_[i]}:{res['per_class_recall'][i]:.3f}" for i in range(len(le.classes_))])
        lines.append(f"| {name} | {res['cv']:.5f} | {recall_str} | {overlap_results[name]:.3f} |")
    lines.append("")
    lines.append(f"## M2 选择标准\n")
    lines.append(f"- CV >= 0.94 且 与 LGB 错误重叠率 < 0.95")
    lines.append(f"- 入选模型：{selected}\n")
    lines.append("## M3 集成结果\n")
    lines.append("| Ensemble | CV | Per-class Recall |")
    lines.append("| --- | --- | --- |")
    for ens in ensemble_results:
        recall_str = ", ".join([f"{le.classes_[i]}:{ens['per_class_recall'][i]:.3f}" for i in range(len(le.classes_))])
        lines.append(f"| {ens['name']} | {ens['cv']:.5f} | {recall_str} |")
    lines.append("")
    lines.append(f"## M4 阈值校准\n")
    lines.append(f"- 校准前最佳 CV：{best_ens['cv']:.5f}")
    lines.append(f"- 校准后 CV：**{tuned_score:.5f}**")
    lines.append(f"- Offsets：{dict(zip(le.classes_, best_offsets.round(5).tolist()))}\n")
    prev_best = 0.94959
    lines.append(f"- vs P3 LGB 单模型 {prev_best}: {tuned_score - prev_best:+.5f}\n")
    if tuned_score > prev_best:
        lines.append("建议提交 `submissions/m4_diverse_ensemble.csv`。")
    else:
        lines.append("集成未超过 LGB 单模型，建议仍使用 `submissions/p3_tuned_threshold.csv`。")
    (REPORTS_DIR / "m0_m4_diverse_ensemble.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nReport saved to reports/m0_m4_diverse_ensemble.md")


if __name__ == "__main__":
    main()
