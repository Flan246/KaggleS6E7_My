"""Phase 0: Feature engineering ablation for S6E7.

Uses a single stratified validation split for fast ablation,
then runs full 5-fold CV on the best feature set.

Usage:
    source .venv/Scripts/activate
    python src/p0_feature_engineering.py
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
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from config import DATA_PROCESSED, DATA_RAW, LOGS_DIR, REPORTS_DIR, SEED, TARGET_COL

warnings.filterwarnings("ignore")

DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    train = pd.read_csv(DATA_RAW / "train.csv")
    test = pd.read_csv(DATA_RAW / "test.csv")
    return train, test


def build_base_features(df):
    num_cols = [
        "sleep_duration", "heart_rate", "bmi", "calorie_expenditure",
        "step_count", "exercise_duration", "water_intake",
    ]
    cat_cols = [
        "diet_type", "stress_level", "sleep_quality",
        "physical_activity_level", "smoking_alcohol", "gender",
    ]
    return df.copy(), num_cols, cat_cols


def add_missing_indicators(df, num_cols, cat_cols):
    df = df.copy()
    for col in num_cols + cat_cols:
        df[f"{col}_missing"] = df[col].isnull().astype(int)
    return df


def add_numeric_interactions(df, num_cols):
    df = df.copy()
    df["calorie_per_step"] = df["calorie_expenditure"] / (df["step_count"] + 1)
    df["calorie_per_exercise"] = df["calorie_expenditure"] / (df["exercise_duration"] + 1)
    df["step_per_exercise"] = df["step_count"] / (df["exercise_duration"] + 1)
    df["water_per_bmi"] = df["water_intake"] / (df["bmi"] + 0.1)
    df["bmi_heart_rate"] = df["bmi"] * df["heart_rate"]
    df["exercise_sleep_ratio"] = df["exercise_duration"] / (df["sleep_duration"] + 0.1)
    df["heart_rate_bmi_ratio"] = df["heart_rate"] / (df["bmi"] + 0.1)
    df["sleep_bmi_interaction"] = df["sleep_duration"] * df["bmi"]
    return df


def add_polynomial_features(df, num_cols):
    df = df.copy()
    for col in num_cols:
        df[f"{col}_sq"] = df[col] ** 2
    return df


def add_bins(df, num_cols, n_bins=5):
    df = df.copy()
    for col in num_cols:
        df[f"{col}_bin"] = pd.qcut(df[col], q=n_bins, labels=False, duplicates="drop")
    return df


def target_encode_cv(X, y, col, n_splits=5):
    te = np.zeros(len(X))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for tr_idx, val_idx in cv.split(X, y):
        means = pd.Series(y.iloc[tr_idx]).groupby(X.iloc[tr_idx][col]).mean()
        te[val_idx] = X.iloc[val_idx][col].map(means)
    return pd.Series(te, index=X.index, name=f"{col}_te")


def add_target_encoding(train_df, test_df, y, cat_cols):
    train = train_df.copy()
    test = test_df.copy()
    le_y = LabelEncoder()
    y_enc = le_y.fit_transform(y)
    for col in cat_cols:
        train[f"{col}_te"] = target_encode_cv(train, pd.Series(y_enc), col)
        global_means = pd.Series(y_enc).groupby(train[col]).mean()
        test[f"{col}_te"] = test[col].map(global_means)
    return train, test


def build_pipeline(num_cols, cat_cols, n_estimators=300):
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
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        objective="multiclass",
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def evaluate_with_holdout(X_tr, X_val, y_tr, y_val, num_cols, cat_cols):
    pipeline = build_pipeline(num_cols, cat_cols, n_estimators=300)
    pipeline.fit(X_tr, y_tr)
    val_pred = pipeline.predict(X_val)
    score = balanced_accuracy_score(y_val, val_pred)
    per_class = recall_score(y_val, val_pred, average=None, labels=np.arange(len(np.unique(y_tr))))
    return score, per_class


def run_full_cv(X, y_enc, num_cols, cat_cols, n_estimators=1000):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_preds = np.zeros((len(X), len(np.unique(y_enc))), dtype=np.float32)
    fold_scores = []
    for tr_idx, val_idx in cv.split(X, y_enc):
        pipeline = build_pipeline(num_cols, cat_cols, n_estimators=n_estimators)
        pipeline.fit(X.iloc[tr_idx], y_enc[tr_idx])
        val_proba = pipeline.predict_proba(X.iloc[val_idx])
        oof_preds[val_idx] = val_proba
        fold_scores.append(balanced_accuracy_score(y_enc[val_idx], np.argmax(val_proba, axis=1)))
    oof_pred = np.argmax(oof_preds, axis=1)
    overall = balanced_accuracy_score(y_enc, oof_pred)
    per_class = recall_score(y_enc, oof_pred, average=None, labels=np.arange(len(np.unique(y_enc))))
    return overall, per_class, oof_preds, fold_scores


def main():
    print("Loading data...")
    train, test = load_data()
    le = LabelEncoder()
    y_enc = le.fit_transform(train[TARGET_COL])

    # Build feature sets
    df_base, num_cols, cat_cols = build_base_features(train)
    df_test_base, _, _ = build_base_features(test)

    feature_sets = {}
    feature_sets["baseline"] = (df_base.copy(), df_test_base.copy(), num_cols, cat_cols)

    df = add_missing_indicators(df_base, num_cols, cat_cols)
    df_test = add_missing_indicators(df_test_base, num_cols, cat_cols)
    mi_cols = [c for c in df.columns if c.endswith("_missing")]
    feature_sets["+missing_indicators"] = (df.copy(), df_test.copy(), num_cols + mi_cols, cat_cols)

    df = add_numeric_interactions(df, num_cols)
    df_test = add_numeric_interactions(df_test, num_cols)
    int_cols = ["calorie_per_step", "calorie_per_exercise", "step_per_exercise",
                "water_per_bmi", "bmi_heart_rate", "exercise_sleep_ratio",
                "heart_rate_bmi_ratio", "sleep_bmi_interaction"]
    feature_sets["+numeric_interactions"] = (df.copy(), df_test.copy(), num_cols + mi_cols + int_cols, cat_cols)

    df = add_polynomial_features(df, num_cols)
    df_test = add_polynomial_features(df_test, num_cols)
    poly_cols = [f"{c}_sq" for c in num_cols]
    feature_sets["+polynomial"] = (df.copy(), df_test.copy(),
                                   num_cols + mi_cols + int_cols + poly_cols, cat_cols)

    df = add_bins(df, num_cols)
    df_test = add_bins(df_test, num_cols)
    bin_cols = [f"{c}_bin" for c in num_cols]
    feature_sets["+bins"] = (df.copy(), df_test.copy(),
                             num_cols + mi_cols + int_cols + poly_cols + bin_cols, cat_cols)

    df_te, df_test_te = add_target_encoding(df, df_test, train[TARGET_COL], cat_cols)
    te_cols = [f"{c}_te" for c in cat_cols]
    feature_sets["+target_encoding"] = (df_te.copy(), df_test_te.copy(),
                                        num_cols + mi_cols + int_cols + poly_cols + bin_cols + te_cols,
                                        cat_cols)

    # Holdout split for fast ablation
    X_full = train.drop(columns=[TARGET_COL, "id"])
    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_enc, test_size=0.2, random_state=SEED, stratify=y_enc
    )

    print("\nRunning fast ablation on holdout set...")
    ablation_results = []
    for name, (df_fs, df_test_fs, fs_num_cols, fs_cat_cols) in feature_sets.items():
        # Prepare features for this set
        X_tr_fs = X_train.copy()
        X_val_fs = X_val.copy()
        for col in df_fs.columns:
            if col not in [TARGET_COL, "id"]:
                if col not in X_tr_fs.columns:
                    X_tr_fs[col] = df_fs.loc[X_train.index, col]
                    X_val_fs[col] = df_fs.loc[X_val.index, col]
        # Use only the feature set columns
        use_cols = fs_num_cols + fs_cat_cols
        X_tr_fs = X_tr_fs[use_cols]
        X_val_fs = X_val_fs[use_cols]

        score, per_class = evaluate_with_holdout(X_tr_fs, X_val_fs, y_train, y_val, fs_num_cols, fs_cat_cols)
        ablation_results.append({
            "name": name,
            "holdout_score": score,
            "per_class_recall": per_class.round(5).tolist(),
            "num_features": len(use_cols),
        })
        print(f"  {name}: holdout={score:.5f}, features={len(use_cols)}, per-class={per_class.round(3).tolist()}")

    # Select best feature set by holdout score
    best_name = max(ablation_results, key=lambda x: x["holdout_score"])["name"]
    print(f"\nBest feature set from ablation: {best_name}")

    # Run full 5-fold CV on best feature set
    df_best, df_test_best, best_num_cols, best_cat_cols = feature_sets[best_name]
    X_best = df_best.drop(columns=[TARGET_COL, "id"])
    X_test_best = df_test_best.drop(columns=["id"])
    for col in X_best.columns:
        if col not in X_test_best.columns:
            X_test_best[col] = np.nan
    X_test_best = X_test_best[X_best.columns]

    print("\nRunning full 5-fold CV on best feature set...")
    overall, per_class, oof_preds, fold_scores = run_full_cv(
        X_best, y_enc, best_num_cols, best_cat_cols, n_estimators=1000
    )
    print(f"Best feature set full CV: {overall:.5f}")
    print(f"Per-class recall: {per_class.round(5).tolist()}")
    print(f"Fold scores: {[round(s, 5) for s in fold_scores]}")

    # Generate test predictions for best feature set
    test_preds = np.zeros((len(X_test_best), len(le.classes_)), dtype=np.float32)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr_idx, val_idx in cv.split(X_best, y_enc):
        pipeline = build_pipeline(best_num_cols, best_cat_cols, n_estimators=1000)
        pipeline.fit(X_best.iloc[tr_idx], y_enc[tr_idx])
        test_preds += pipeline.predict_proba(X_test_best) / cv.n_splits

    # Save artifacts
    np.save(DATA_PROCESSED / "p0_best_oof_preds.npy", oof_preds)
    np.save(DATA_PROCESSED / "p0_best_test_preds.npy", test_preds)

    with open(LOGS_DIR / "p0_feature_engineering.json", "w") as f:
        json.dump({
            "ablation": ablation_results,
            "best_name": best_name,
            "best_cv": round(overall, 6),
            "best_per_class_recall": per_class.round(6).tolist(),
            "best_fold_scores": [round(s, 6) for s in fold_scores],
        }, f, indent=2)

    # Report
    lines = ["# Phase 0 特征工程消融报告\n"]
    lines.append("## 快速消融（20% holdout）\n")
    lines.append("| Feature Set | Holdout Score | Features | Per-class Recall |")
    lines.append("| --- | --- | --- | --- |")
    classes = le.classes_
    for r in ablation_results:
        recall_str = ", ".join([f"{classes[i]}:{r['per_class_recall'][i]:.3f}" for i in range(len(classes))])
        lines.append(f"| {r['name']} | {r['holdout_score']:.5f} | {r['num_features']} | {recall_str} |")
    lines.append("")
    lines.append(f"## 最优特征集全量 5-Fold CV\n")
    lines.append(f"- **Feature set**: {best_name}")
    lines.append(f"- **CV Balanced Accuracy**: {overall:.5f}")
    lines.append(f"- **Per-class recall**: {dict(zip(classes, per_class.round(5).tolist()))}")
    lines.append(f"- **Fold scores**: {[round(s, 5) for s in fold_scores]}\n")
    baseline_cv = 0.90762  # from previous run
    lines.append(f"- **vs baseline delta**: {overall - baseline_cv:+.5f}\n")
    lines.append("下一步：用最优特征集进入 P1 多模型集成。")
    (REPORTS_DIR / "p0_feature_engineering.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nReport saved to reports/p0_feature_engineering.md")


if __name__ == "__main__":
    main()
