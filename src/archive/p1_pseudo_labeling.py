"""P1: Pseudo-labeling / self-training for S6E7.

Uses high-confidence predictions from the best XGB weighted model
as pseudo-labels for test data, augments training set, and re-trains.

Usage:
    source .venv/Scripts/activate
    python src/p1_pseudo_labeling.py
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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
        n_estimators=1000, learning_rate=0.05, num_leaves=31,
        objective="multiclass", class_weight="balanced",
        random_state=SEED, n_jobs=-1, verbose=-1,
    )


def generate_pseudo_labels(train_df, test_df, num_cols, cat_cols):
    """Train XGB weighted on all train and predict test with confidence."""
    import xgboost as xgb
    X = train_df[num_cols + cat_cols]
    y = train_df[TARGET_COL].map({c: i for i, c in enumerate(sorted(train_df[TARGET_COL].unique()))}).values
    X_test = test_df[num_cols + cat_cols]

    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_proc = preprocessor.fit_transform(X)
    X_test_proc = preprocessor.transform(X_test)

    classes, counts = np.unique(y, return_counts=True)
    weights = len(y) / (len(classes) * counts)
    sample_weight = np.array([weights[yi] for yi in y])

    model = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        objective="multi:softprob", eval_metric="mlogloss",
        random_state=SEED, n_jobs=-1, verbosity=0,
    )
    model.fit(X_proc, y, sample_weight=sample_weight)
    test_probs = model.predict_proba(X_test_proc)
    return test_probs


def run_cv_with_pseudo(train_df, pseudo_df, y_enc, num_cols, cat_cols, n_splits=5):
    """
    CV where each fold trains on (train[tr_idx] + pseudo) and validates on train[val_idx].
    Pseudo labels are kept constant; only real train labels are used for validation.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof_preds = np.zeros((len(train_df), len(np.unique(y_enc))), dtype=np.float64)
    fold_scores = []

    # Prepare pseudo data
    X_pseudo = pseudo_df[num_cols + cat_cols]
    y_pseudo = pseudo_df[TARGET_COL].values

    for fold, (tr_idx, val_idx) in enumerate(cv.split(train_df, y_enc), 1):
        X_train_fold = pd.concat([train_df.iloc[tr_idx][num_cols + cat_cols], X_pseudo], axis=0, ignore_index=True)
        y_train_fold = np.concatenate([y_enc[tr_idx], y_pseudo])
        X_val_fold = train_df.iloc[val_idx][num_cols + cat_cols]
        y_val_fold = y_enc[val_idx]

        preprocessor = build_preprocessor(num_cols, cat_cols)
        X_tr_proc = preprocessor.fit_transform(X_train_fold)
        X_val_proc = preprocessor.transform(X_val_fold)

        model = build_model()
        model.fit(X_tr_proc, y_train_fold)

        val_proba = model.predict_proba(X_val_proc)
        oof_preds[val_idx] = val_proba
        fold_scores.append(balanced_accuracy_score(y_val_fold, np.argmax(val_proba, axis=1)))
        print(f"  Fold {fold}: {fold_scores[-1]:.5f}")

    oof_pred = np.argmax(oof_preds, axis=1)
    overall = balanced_accuracy_score(y_enc, oof_pred)
    per_class = recall_score(y_enc, oof_pred, average=None, labels=np.arange(len(np.unique(y_enc))))
    return overall, per_class, oof_preds, fold_scores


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

    # Generate pseudo labels
    print("\nGenerating pseudo-labels for test set...")
    test_probs = generate_pseudo_labels(train, test, num_cols, cat_cols)
    test_pred = np.argmax(test_probs, axis=1)
    test_conf = np.max(test_probs, axis=1)

    print(f"Test prediction distribution: {pd.Series(test_pred).value_counts().to_dict()}")

    # Try multiple confidence thresholds
    thresholds = [0.90, 0.93, 0.95, 0.97]
    best_result = None
    all_results = []

    for threshold in thresholds:
        mask = test_conf >= threshold
        n_pseudo = mask.sum()
        if n_pseudo < 1000:
            print(f"Threshold {threshold}: only {n_pseudo} pseudo-labels, skip")
            continue



        pseudo_test = test.loc[mask].copy()
        pseudo_test[TARGET_COL] = test_pred[mask]

        # Balance pseudo labels with simple loop
        samples = []
        for cls in np.unique(test_pred[mask]):
            cls_df = pseudo_test[pseudo_test[TARGET_COL] == cls]
            n_sample = min(len(cls_df), 5000)
            samples.append(cls_df.sample(n=n_sample, random_state=SEED))
        pseudo_by_class = pd.concat(samples, axis=0, ignore_index=True)
        print(f"\nThreshold {threshold}: total pseudo={n_pseudo}, balanced pseudo={len(pseudo_by_class)}")
        print(f"Pseudo label distribution: {pseudo_by_class[TARGET_COL].value_counts().to_dict()}")
        overall, per_class, oof_preds, fold_scores = run_cv_with_pseudo(
            train, pseudo_by_class, y_enc, num_cols, cat_cols, n_splits=5
        )
        print(f"CV with pseudo-labels: {overall:.5f}, per-class: {per_class.round(4).tolist()}")

        result = {
            "threshold": threshold,
            "n_pseudo_total": int(n_pseudo),
            "n_pseudo_balanced": len(pseudo_by_class),
            "cv": round(overall, 6),
            "per_class_recall": per_class.round(6).tolist(),
            "fold_scores": [round(s, 6) for s in fold_scores],
        }
        all_results.append(result)

        if best_result is None or overall > best_result["cv"]:
            best_result = result
            best_threshold = threshold
            best_pseudo = pseudo_by_class
            best_oof = oof_preds

    print(f"\nBest pseudo-labeling setup: threshold={best_threshold}, CV={best_result['cv']:.5f}")

    # Save logs
    with open(LOGS_DIR / "p1_pseudo_labeling.json", "w") as f:
        json.dump({
            "all_results": all_results,
            "best": best_result,
        }, f, indent=2)

    # Generate test predictions with best setup
    print("\nGenerating final test predictions...")
    X_aug = pd.concat([train[num_cols + cat_cols], best_pseudo[num_cols + cat_cols]], axis=0, ignore_index=True)
    y_aug = np.concatenate([y_enc, best_pseudo[TARGET_COL].values])
    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_aug_proc = preprocessor.fit_transform(X_aug)
    X_test_proc = preprocessor.transform(test[num_cols + cat_cols])
    model = build_model()
    model.fit(X_aug_proc, y_aug)
    test_preds = model.predict_proba(X_test_proc)

    # Threshold calibration on best OOF
    from scipy.optimize import minimize
    def apply_offsets(probs, offsets):
        log_probs = np.log(np.clip(probs, 1e-12, 1.0))
        adjusted = log_probs + offsets
        exp_adj = np.exp(adjusted - adjusted.max(axis=1, keepdims=True))
        return exp_adj / exp_adj.sum(axis=1, keepdims=True)

    def obj(offsets):
        adj = apply_offsets(best_oof, offsets)
        return -balanced_accuracy_score(y_enc, np.argmax(adj, axis=1))
    result = minimize(obj, x0=np.zeros(len(le.classes_)), method="Powell", options={"maxiter": 500})
    best_offsets = result.x - result.x.mean()
    adj_oof = apply_offsets(best_oof, best_offsets)
    tuned_cv = balanced_accuracy_score(y_enc, np.argmax(adj_oof, axis=1))
    tuned_per_class = recall_score(y_enc, np.argmax(adj_oof, axis=1), average=None, labels=np.arange(len(le.classes_)))
    print(f"After threshold calibration: {tuned_cv:.5f}, per-class: {tuned_per_class.round(4).tolist()}")

    adj_test = apply_offsets(test_preds, best_offsets)
    submission = pd.DataFrame({
        "id": test["id"],
        TARGET_COL: le.inverse_transform(np.argmax(adj_test, axis=1)),
    })
    submission_path = SUBMISSIONS_DIR / "p1_pseudo_labeling.csv"
    submission.to_csv(submission_path, index=False)
    print(f"\nSubmission saved to: {submission_path}")

    # Report
    lines = ["# P1 伪标签 / 自训练报告\n"]
    lines.append("## 不同置信度阈值结果\n")
    lines.append("| Threshold | Total Pseudo | Balanced Pseudo | CV | Per-class Recall |")
    lines.append("| --- | --- | --- | --- | --- |")
    for r in all_results:
        recall_str = ", ".join([f"{le.classes_[i]}:{r['per_class_recall'][i]:.3f}" for i in range(len(le.classes_))])
        lines.append(f"| {r['threshold']:.2f} | {r['n_pseudo_total']} | {r['n_pseudo_balanced']} | {r['cv']:.5f} | {recall_str} |")
    lines.append("")
    lines.append(f"## 最佳设置\n")
    lines.append(f"- **Threshold**: {best_threshold}")
    lines.append(f"- **CV before calibration**: {best_result['cv']:.5f}")
    lines.append(f"- **CV after calibration**: {tuned_cv:.5f}")
    lines.append(f"- **Per-class recall**: {dict(zip(le.classes_, tuned_per_class.round(5).tolist()))}\n")
    baseline = 0.94989
    lines.append(f"- **vs M4 best {baseline}**: {tuned_cv - baseline:+.5f}\n")
    if tuned_cv > baseline:
        lines.append("✅ 建议上传 `submissions/p1_pseudo_labeling.csv`。")
    else:
        lines.append("❌ 伪标签未带来提升，仍使用 `submissions/m4_diverse_ensemble.csv` 或 `p3_tuned_threshold.csv`。")
    (REPORTS_DIR / "p1_pseudo_labeling.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nReport saved to reports/p1_pseudo_labeling.md")


if __name__ == "__main__":
    main()
