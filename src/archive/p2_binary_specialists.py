"""P2: Binary specialist models for S6E7 at-risk boundaries.

Trains two binary classifiers:
  1. at-risk vs fit
  2. at-risk vs unhealthy

Combines their OOF probabilities with the multi-class LGB model.

Usage:
    source .venv/Scripts/activate
    python src/p2_binary_specialists.py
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


def build_lgb_binary():
    return lgb.LGBMClassifier(
        n_estimators=1000, learning_rate=0.05, num_leaves=31,
        objective="binary", class_weight="balanced",
        random_state=SEED, n_jobs=-1, verbose=-1,
    )


def build_lgb_multi():
    return lgb.LGBMClassifier(
        n_estimators=1000, learning_rate=0.05, num_leaves=31,
        objective="multiclass", class_weight="balanced",
        random_state=SEED, n_jobs=-1, verbose=-1,
    )


def train_binary_cv(X, y_binary, num_cols, cat_cols, n_splits=5):
    """Train binary LGB with 5-fold CV, return OOF probabilities for positive class."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X))
    fold_scores = []
    for tr_idx, val_idx in cv.split(X, y_binary):
        preprocessor = build_preprocessor(num_cols, cat_cols)
        X_tr_proc = preprocessor.fit_transform(X.iloc[tr_idx])
        X_val_proc = preprocessor.transform(X.iloc[val_idx])
        model = build_lgb_binary()
        model.fit(X_tr_proc, y_binary[tr_idx])
        oof[val_idx] = model.predict_proba(X_val_proc)[:, 1]
        fold_scores.append(balanced_accuracy_score(y_binary[val_idx], (model.predict_proba(X_val_proc)[:, 1] > 0.5).astype(int)))
    return oof, fold_scores


def train_multi_cv(X, y_enc, num_cols, cat_cols, n_splits=5):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = np.zeros((len(X), len(np.unique(y_enc))))
    fold_scores = []
    for tr_idx, val_idx in cv.split(X, y_enc):
        preprocessor = build_preprocessor(num_cols, cat_cols)
        X_tr_proc = preprocessor.fit_transform(X.iloc[tr_idx])
        X_val_proc = preprocessor.transform(X.iloc[val_idx])
        model = build_lgb_multi()
        model.fit(X_tr_proc, y_enc[tr_idx])
        oof[val_idx] = model.predict_proba(X_val_proc)
        fold_scores.append(balanced_accuracy_score(y_enc[val_idx], np.argmax(oof[val_idx], axis=1)))
    return oof, fold_scores


def combine_probs(multi_oof, fit_specialist_oof, unhealthy_specialist_oof,
                  y_enc, class_to_idx, w_fit=1.0, w_unhealthy=1.0):
    """
    Combine multi-class probs with binary specialist probs.
    specialist_oof is P(positive class | binary task).
    We boost fit/unhealthy probs by specialist confidence.
    """
    combined = multi_oof.copy()
    ar_idx = class_to_idx["at-risk"]
    fit_idx = class_to_idx["fit"]
    unh_idx = class_to_idx["unhealthy"]

    # For at-risk vs fit specialist: P(fit) is stored in fit_specialist_oof
    # Boost fit, reduce at-risk proportionally
    combined[:, fit_idx] *= (1 + w_fit * fit_specialist_oof)
    combined[:, ar_idx] *= (1 + w_fit * (1 - fit_specialist_oof))

    # For at-risk vs unhealthy specialist
    combined[:, unh_idx] *= (1 + w_unhealthy * unhealthy_specialist_oof)
    combined[:, ar_idx] *= (1 + w_unhealthy * (1 - unhealthy_specialist_oof))

    # Renormalize
    combined /= combined.sum(axis=1, keepdims=True)
    return combined


def grid_search_combine(multi_oof, fit_spec_oof, unh_spec_oof, y_enc, class_to_idx):
    best_score = -1
    best_params = None
    best_combined = None
    for w_fit in np.arange(0.0, 2.1, 0.2):
        for w_unh in np.arange(0.0, 2.1, 0.2):
            combined = combine_probs(multi_oof, fit_spec_oof, unh_spec_oof, y_enc, class_to_idx, w_fit, w_unh)
            pred = np.argmax(combined, axis=1)
            score = balanced_accuracy_score(y_enc, pred)
            if score > best_score:
                best_score = score
                best_params = (w_fit, w_unh)
                best_combined = combined
    return best_score, best_params, best_combined


def main():
    print("Loading data...")
    train = pd.read_csv(DATA_RAW / "train.csv")
    test = pd.read_csv(DATA_RAW / "test.csv")
    le = LabelEncoder()
    y_enc = le.fit_transform(train[TARGET_COL])
    class_to_idx = {c: i for i, c in enumerate(le.classes_)}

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

    # Multi-class LGB
    print("\nTraining multi-class LGB...")
    multi_oof, multi_fold_scores = train_multi_cv(X, y_enc, num_cols + mi_cols, cat_cols)
    multi_cv = balanced_accuracy_score(y_enc, np.argmax(multi_oof, axis=1))
    print(f"Multi-class CV: {multi_cv:.5f}")

    # Binary at-risk vs fit
    print("\nTraining binary specialist: at-risk vs fit...")
    ar_idx = class_to_idx["at-risk"]
    fit_idx = class_to_idx["fit"]
    mask_af = (y_enc == ar_idx) | (y_enc == fit_idx)
    y_af = (y_enc[mask_af] == fit_idx).astype(int)
    fit_spec_oof_full = np.zeros(len(train))
    fit_spec_oof_full[mask_af], fit_fold_scores = train_binary_cv(
        X[mask_af], y_af, num_cols + mi_cols, cat_cols
    )
    print(f"at-risk vs fit AUC-ish CV: {balanced_accuracy_score(y_af, (fit_spec_oof_full[mask_af] > 0.5).astype(int)):.5f}")

    # Binary at-risk vs unhealthy
    print("\nTraining binary specialist: at-risk vs unhealthy...")
    unh_idx = class_to_idx["unhealthy"]
    mask_au = (y_enc == ar_idx) | (y_enc == unh_idx)
    y_au = (y_enc[mask_au] == unh_idx).astype(int)
    unh_spec_oof_full = np.zeros(len(train))
    unh_spec_oof_full[mask_au], unh_fold_scores = train_binary_cv(
        X[mask_au], y_au, num_cols + mi_cols, cat_cols
    )
    print(f"at-risk vs unhealthy AUC-ish CV: {balanced_accuracy_score(y_au, (unh_spec_oof_full[mask_au] > 0.5).astype(int)):.5f}")

    # Grid search combination
    print("\nSearching for best combination weights...")
    best_score, best_params, best_combined = grid_search_combine(
        multi_oof, fit_spec_oof_full, unh_spec_oof_full, y_enc, class_to_idx
    )
    print(f"Best combined CV: {best_score:.5f}, weights: fit={best_params[0]:.2f}, unhealthy={best_params[1]:.2f}")
    best_pred = np.argmax(best_combined, axis=1)
    best_per_class = recall_score(y_enc, best_pred, average=None, labels=np.arange(len(le.classes_)))
    print(f"Per-class recall: {best_per_class.round(4).tolist()}")

    # Save OOF
    np.save(DATA_PROCESSED / "p2_multi_oof.npy", multi_oof)
    np.save(DATA_PROCESSED / "p2_fit_spec_oof.npy", fit_spec_oof_full)
    np.save(DATA_PROCESSED / "p2_unh_spec_oof.npy", unh_spec_oof_full)

    # Test predictions
    print("\nGenerating test predictions...")
    preprocessor = build_preprocessor(num_cols + mi_cols, cat_cols)
    X_proc = preprocessor.fit_transform(X)
    X_test_proc = preprocessor.transform(X_test)

    # Multi-class test
    multi_model = build_lgb_multi()
    multi_model.fit(X_proc, y_enc)
    multi_test = multi_model.predict_proba(X_test_proc)

    # Fit specialist test
    fit_model = build_lgb_binary()
    fit_model.fit(X_proc[mask_af], y_af)
    fit_test = fit_model.predict_proba(X_test_proc)[:, 1]

    # Unh specialist test
    unh_model = build_lgb_binary()
    unh_model.fit(X_proc[mask_au], y_au)
    unh_test = unh_model.predict_proba(X_test_proc)[:, 1]

    combined_test = combine_probs(
        multi_test, fit_test, unh_test, y_enc, class_to_idx,
        best_params[0], best_params[1]
    )

    submission = pd.DataFrame({
        "id": test["id"],
        TARGET_COL: le.inverse_transform(np.argmax(combined_test, axis=1)),
    })
    submission_path = SUBMISSIONS_DIR / "p2_binary_specialists.csv"
    submission.to_csv(submission_path, index=False)
    print(f"\nSubmission saved to: {submission_path}")

    # Save logs
    with open(LOGS_DIR / "p2_binary_specialists.json", "w") as f:
        json.dump({
            "multi_cv": round(multi_cv, 6),
            "combined_cv": round(best_score, 6),
            "best_weights": {"w_fit": round(best_params[0], 2), "w_unhealthy": round(best_params[1], 2)},
            "per_class_recall": best_per_class.round(6).tolist(),
        }, f, indent=2)

    # Report
    lines = ["# P2 二分类专攻模型报告\n"]
    lines.append("## 单模型表现\n")
    lines.append(f"- **Multi-class LGB CV**: {multi_cv:.5f}")
    lines.append(f"- **at-risk vs fit specialist 二分类 CV**: {balanced_accuracy_score(y_af, (fit_spec_oof_full[mask_af] > 0.5).astype(int)):.5f}")
    lines.append(f"- **at-risk vs unhealthy specialist 二分类 CV**: {balanced_accuracy_score(y_au, (unh_spec_oof_full[mask_au] > 0.5).astype(int)):.5f}\n")
    lines.append("## 组合后表现\n")
    lines.append(f"- **Combined CV**: {best_score:.5f}")
    lines.append(f"- **Best weights**: w_fit={best_params[0]:.2f}, w_unhealthy={best_params[1]:.2f}")
    lines.append(f"- **Per-class recall**: {dict(zip(le.classes_, best_per_class.round(5).tolist()))}\n")
    baseline = 0.94989
    delta = best_score - baseline
    lines.append(f"- **vs M4 best {baseline}**: {delta:+.5f}\n")
    if delta >= 0.0005:
        lines.append("✅ CV 提升 ≥ 0.0005，建议上传 `submissions/p2_binary_specialists.csv`。")
    elif delta > 0:
        lines.append("⚠️ CV 有提升但 < 0.0005，可上传验证。")
    else:
        lines.append("❌ CV 无提升，此方向效果有限。")
    (REPORTS_DIR / "p2_binary_specialists.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nReport saved to reports/p2_binary_specialists.md")


if __name__ == "__main__":
    main()
