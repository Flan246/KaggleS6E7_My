"""F1: Confusion-boundary feature engineering for S6E7.

Tests feature groups inspired by F0 error analysis:
  1. Health/risk composite scores
  2. Lifestyle consistency + missing patterns
  3. BMI / stress / activity interactions

Usage:
    source .venv/Scripts/activate
    python src/f1_features.py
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


def add_missing_indicators(df, num_cols, cat_cols):
    df = df.copy()
    for col in num_cols + cat_cols:
        df[f"{col}_missing"] = df[col].isnull().astype(int)
    return df


def add_group1_health_risk_scores(df):
    """Health/risk composite scores based on F0 insights."""
    df = df.copy()
    # Sleep deficiency: short sleep + poor quality
    df["sleep_deficiency_score"] = (
        (df["sleep_duration"] < 6).astype(int) +
        (df["sleep_quality"] == "poor").astype(int)
    )
    # Healthy lifestyle score
    df["healthy_lifestyle_score"] = (
        (df["physical_activity_level"] == "active").astype(int) +
        (df["sleep_quality"].isin(["good", "average"])).astype(int) +
        (df["stress_level"] == "low").astype(int) +
        (df["smoking_alcohol"] == "no").astype(int)
    )
    # Risk lifestyle score
    df["risk_lifestyle_score"] = (
        (df["physical_activity_level"] == "sedentary").astype(int) +
        (df["sleep_quality"] == "poor").astype(int) +
        (df["stress_level"] == "high").astype(int) +
        (df["smoking_alcohol"] == "yes").astype(int)
    )
    # Stress-sleep mismatch
    df["high_stress_low_sleep"] = (
        (df["stress_level"] == "high") & (df["sleep_duration"] < 6)
    ).astype(int)
    # Active but high stress
    df["active_high_stress"] = (
        (df["physical_activity_level"] == "active") & (df["stress_level"] == "high")
    ).astype(int)
    return df


def add_group2_lifestyle_consistency(df):
    """Lifestyle consistency and missing pattern combinations."""
    df = df.copy()
    # Sedentary but high calorie
    df["sedentary_high_calorie"] = (
        (df["physical_activity_level"] == "sedentary") & (df["calorie_expenditure"] > df["calorie_expenditure"].quantile(0.75))
    ).astype(int)
    # Active but low step
    df["active_low_step"] = (
        (df["physical_activity_level"] == "active") & (df["step_count"] < df["step_count"].quantile(0.25))
    ).astype(int)
    # High exercise but low calorie
    df["high_exercise_low_calorie"] = (
        (df["exercise_duration"] > df["exercise_duration"].quantile(0.75)) &
        (df["calorie_expenditure"] < df["calorie_expenditure"].quantile(0.25))
    ).astype(int)
    # Count of missing key health indicators
    key_cols = ["sleep_duration", "heart_rate", "bmi", "calorie_expenditure", "step_count", "exercise_duration", "water_intake"]
    df["num_missing_key"] = df[key_cols].isnull().sum(axis=1)
    # Missing stress + sleep quality
    df["missing_stress_sleepqual"] = (
        df["stress_level"].isnull() & df["sleep_quality"].isnull()
    ).astype(int)
    return df


def add_group3_interactions(df):
    """BMI / stress / activity interactions."""
    df = df.copy()
    # BMI × activity level (activity encoded as ordinal-like)
    activity_map = {"sedentary": 0, "moderate": 1, "active": 2}
    df["physical_activity_num"] = df["physical_activity_level"].map(activity_map)
    df["bmi_x_activity"] = df["bmi"] * df["physical_activity_num"]
    # Stress × sleep duration
    stress_map = {"low": 0, "medium": 1, "high": 2}
    df["stress_num"] = df["stress_level"].map(stress_map)
    df["stress_x_sleep"] = df["stress_num"] * df["sleep_duration"]
    # BMI × stress
    df["bmi_x_stress"] = df["bmi"] * df["stress_num"]
    # Smoking × heart rate / bmi
    smoking_map = {"no": 0, "occasional": 1, "yes": 2}
    df["smoking_num"] = df["smoking_alcohol"].map(smoking_map)
    df["smoking_x_heart_rate"] = df["smoking_num"] * df["heart_rate"]
    df["smoking_x_bmi"] = df["smoking_num"] * df["bmi"]
    # Sleep quality × sleep duration
    sleepqual_map = {"poor": 0, "average": 1, "good": 2}
    df["sleep_quality_num"] = df["sleep_quality"].map(sleepqual_map)
    df["sleep_qual_x_duration"] = df["sleep_quality_num"] * df["sleep_duration"]
    return df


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


def evaluate_holdout(X_tr, X_val, y_tr, y_val, num_cols, cat_cols):
    pipeline = build_pipeline(num_cols, cat_cols, n_estimators=300)
    pipeline.fit(X_tr, y_tr)
    val_pred = pipeline.predict(X_val)
    return balanced_accuracy_score(y_val, val_pred)


def run_full_cv(X, y_enc, num_cols, cat_cols, n_estimators=1000):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_preds = np.zeros((len(X), len(np.unique(y_enc))), dtype=np.float64)
    fold_scores = []
    for tr_idx, val_idx in cv.split(X, y_enc):
        pipeline = build_pipeline(num_cols, cat_cols, n_estimators=n_estimators)
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        preprocessor = pipeline.named_steps["preprocessor"]
        X_tr_proc = preprocessor.fit_transform(X_tr[num_cols + cat_cols])
        X_val_proc = preprocessor.transform(X_val[num_cols + cat_cols])
        model = pipeline.named_steps["model"]
        model.fit(X_tr_proc, y_enc[tr_idx])
        val_proba = model.predict_proba(X_val_proc)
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

    num_cols = [
        "sleep_duration", "heart_rate", "bmi", "calorie_expenditure",
        "step_count", "exercise_duration", "water_intake",
    ]
    cat_cols = [
        "diet_type", "stress_level", "sleep_quality",
        "physical_activity_level", "smoking_alcohol", "gender",
    ]

    # Start from best P0 feature set: baseline + missing indicators
    train = add_missing_indicators(train, num_cols, cat_cols)
    test = add_missing_indicators(test, num_cols, cat_cols)
    mi_cols = [c for c in train.columns if c.endswith("_missing")]

    # Build feature sets
    feature_sets = {}
    base_num = num_cols + mi_cols
    feature_sets["p0_best"] = (train.copy(), test.copy(), base_num, cat_cols)

    df = add_group1_health_risk_scores(train)
    df_test = add_group1_health_risk_scores(test)
    g1_cols = [c for c in df.columns if c not in train.columns]
    feature_sets["+g1_health_risk_scores"] = (df.copy(), df_test.copy(), base_num + g1_cols, cat_cols)

    df = add_group2_lifestyle_consistency(df)
    df_test = add_group2_lifestyle_consistency(df_test)
    g2_cols = [c for c in df.columns if c not in feature_sets["+g1_health_risk_scores"][0].columns]
    feature_sets["+g2_lifestyle_consistency"] = (df.copy(), df_test.copy(), base_num + g1_cols + g2_cols, cat_cols)

    df = add_group3_interactions(df)
    df_test = add_group3_interactions(df_test)
    g3_cols = [c for c in df.columns if c not in feature_sets["+g2_lifestyle_consistency"][0].columns]
    feature_sets["+g3_interactions"] = (df.copy(), df_test.copy(), base_num + g1_cols + g2_cols + g3_cols, cat_cols)

    # Holdout split
    X_full = train.drop(columns=[TARGET_COL, "id"])
    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_enc, test_size=0.2, random_state=SEED, stratify=y_enc
    )

    print("\nRunning fast ablation on holdout set...")
    ablation_results = []
    for name, (df_fs, df_test_fs, fs_num_cols, fs_cat_cols) in feature_sets.items():
        X_tr_fs = X_train.copy()
        X_val_fs = X_val.copy()
        for col in df_fs.columns:
            if col not in [TARGET_COL, "id"]:
                if col not in X_tr_fs.columns:
                    X_tr_fs[col] = df_fs.loc[X_train.index, col]
                    X_val_fs[col] = df_fs.loc[X_val.index, col]
        use_cols = fs_num_cols + fs_cat_cols
        X_tr_fs = X_tr_fs[use_cols]
        X_val_fs = X_val_fs[use_cols]
        score = evaluate_holdout(X_tr_fs, X_val_fs, y_train, y_val, fs_num_cols, fs_cat_cols)
        ablation_results.append({
            "name": name,
            "holdout_score": score,
            "num_features": len(use_cols),
        })
        print(f"  {name}: holdout={score:.5f}, features={len(use_cols)}")

    # Select best and run full CV
    best_name = max(ablation_results, key=lambda x: x["holdout_score"])["name"]
    print(f"\nBest feature set from ablation: {best_name}")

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
    print(f"Full 5-fold CV: {overall:.5f}")
    print(f"Per-class recall: {per_class.round(5).tolist()}")
    print(f"Fold scores: {[round(s, 5) for s in fold_scores]}")

    # Test predictions
    test_preds = np.zeros((len(X_test_best), len(le.classes_)), dtype=np.float64)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr_idx, val_idx in cv.split(X_best, y_enc):
        pipeline = build_pipeline(best_num_cols, best_cat_cols, n_estimators=1000)
        preprocessor = pipeline.named_steps["preprocessor"]
        X_tr_proc = preprocessor.fit_transform(X_best.iloc[tr_idx][best_num_cols + best_cat_cols])
        X_test_proc = preprocessor.transform(X_test_best[best_num_cols + best_cat_cols])
        model = pipeline.named_steps["model"]
        model.fit(X_tr_proc, y_enc[tr_idx])
        test_preds += model.predict_proba(X_test_proc) / cv.n_splits

    np.save(DATA_PROCESSED / "f1_best_oof_preds.npy", oof_preds)
    np.save(DATA_PROCESSED / "f1_best_test_preds.npy", test_preds)

    with open(LOGS_DIR / "f1_features.json", "w") as f:
        json.dump({
            "ablation": ablation_results,
            "best_name": best_name,
            "best_cv": round(overall, 6),
            "best_per_class_recall": per_class.round(6).tolist(),
            "best_fold_scores": [round(s, 6) for s in fold_scores],
        }, f, indent=2)

    # Report
    lines = ["# F1 特征工程报告\n"]
    lines.append("## 快速消融（20% holdout）\n")
    lines.append("| Feature Set | Holdout Score | Features |")
    lines.append("| --- | --- | --- |")
    for r in ablation_results:
        lines.append(f"| {r['name']} | {r['holdout_score']:.5f} | {r['num_features']} |")
    lines.append("")
    lines.append(f"## 最优特征集全量 5-Fold CV\n")
    lines.append(f"- **Feature set**: {best_name}")
    lines.append(f"- **CV Balanced Accuracy**: {overall:.5f}")
    lines.append(f"- **Per-class recall**: {dict(zip(le.classes_, per_class.round(5).tolist()))}")
    lines.append(f"- **Fold scores**: {[round(s, 5) for s in fold_scores]}\n")
    prev_cv = 0.94959
    lines.append(f"- **vs P3 best delta**: {overall - prev_cv:+.5f}\n")
    lines.append("下一步：进入 F3 阈值再校准。")
    (REPORTS_DIR / "f1_features.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nReport saved to reports/f1_features.md")


if __name__ == "__main__":
    main()
