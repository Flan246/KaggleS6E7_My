"""P0: Error-driven advanced feature engineering for S6E7.

Tests feature groups inspired by bottleneck analysis:
  1. Group-wise target encoding for diet_type × gender × physical_activity_level
  2. Group-wise numeric statistics within subspaces
  3. Cluster labels for high-confidence error samples

Usage:
    source .venv/Scripts/activate
    python src/p0_error_driven_features.py
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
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


def add_group_target_encoding(train_df, test_df, y, group_cols):
    """CV-safe target encoding for a group of categorical columns."""
    train = train_df.copy()
    test = test_df.copy()
    le_y = LabelEncoder()
    y_enc = le_y.fit_transform(y)
    group_name = "_".join(group_cols) + "_te"

    # CV-fold target encoding
    te = np.zeros(len(train))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr_idx, val_idx in cv.split(train, y_enc):
        group_means = pd.Series(y_enc[tr_idx]).groupby(
            [train_df.iloc[tr_idx][c] for c in group_cols]
        ).mean()
        te[val_idx] = pd.DataFrame({c: train_df.iloc[val_idx][c] for c in group_cols}).apply(
            lambda row: group_means.get(tuple(row), np.nan), axis=1
        )
    train[group_name] = te

    # Test: global means
    global_means = pd.Series(y_enc).groupby(
        [train_df[c] for c in group_cols]
    ).mean()
    test[group_name] = pd.DataFrame({c: test_df[c] for c in group_cols}).apply(
        lambda row: global_means.get(tuple(row), np.nan), axis=1
    )
    return train, test


def add_group_stats(train_df, test_df, num_cols, group_cols):
    """Add group-wise mean/std/rank of numeric features."""
    train = train_df.copy()
    test = test_df.copy()
    train["_group_key"] = train[group_cols].fillna("MISSING").astype(str).agg("_".join, axis=1)
    test["_group_key"] = test[group_cols].fillna("MISSING").astype(str).agg("_".join, axis=1)

    for col in num_cols:
        # Global group stats from train
        group_mean = train.groupby("_group_key")[col].transform("mean")
        group_std = train.groupby("_group_key")[col].transform("std")
        train[f"{col}_group_mean"] = group_mean
        train[f"{col}_group_std"] = group_std
        train[f"{col}_group_z"] = (train[col] - group_mean) / (group_std + 1e-8)

        # Map to test
        mean_map = train.groupby("_group_key")[col].mean()
        std_map = train.groupby("_group_key")[col].std()
        test[f"{col}_group_mean"] = test["_group_key"].map(mean_map)
        test[f"{col}_group_std"] = test["_group_key"].map(std_map)
        test[f"{col}_group_z"] = (test[col] - test[f"{col}_group_mean"]) / (test[f"{col}_group_std"] + 1e-8)

    train = train.drop(columns=["_group_key"])
    test = test.drop(columns=["_group_key"])
    return train, test


def add_error_cluster_labels(train_df, y, oof_probs, num_cols, n_clusters=5):
    """Cluster high-confidence error samples and add cluster label as feature."""
    train = train_df.copy()
    pred = np.argmax(oof_probs, axis=1)
    conf = np.max(oof_probs, axis=1)
    high_conf_err = (conf > 0.85) & (pred != y)

    # Fill numeric missing for clustering
    X_num = train[num_cols].fillna(train[num_cols].median())

    # Fit KMeans only on high-confidence errors
    err_indices = np.where(high_conf_err)[0]
    if len(err_indices) >= n_clusters:
        kmeans = KMeans(n_clusters=n_clusters, random_state=SEED, n_init=10)
        kmeans.fit(X_num.iloc[err_indices])
        # Assign all samples to nearest cluster
        all_labels = kmeans.predict(X_num)
    else:
        all_labels = np.zeros(len(train))

    train["error_cluster"] = all_labels
    return train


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
        preprocessor = pipeline.named_steps["preprocessor"]
        X_tr_proc = preprocessor.fit_transform(X.iloc[tr_idx][num_cols + cat_cols])
        X_val_proc = preprocessor.transform(X.iloc[val_idx][num_cols + cat_cols])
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

    train = add_missing_indicators(train, num_cols, cat_cols)
    test = add_missing_indicators(test, num_cols, cat_cols)
    mi_cols = [c for c in train.columns if c.endswith("_missing")]

    # Load best OOF for error cluster analysis
    oof_probs = np.load(DATA_PROCESSED / "m0_xgb_weighted_oof.npy")

    # Build feature sets
    feature_sets = {}
    base_num = num_cols + mi_cols
    feature_sets["p0_best"] = (train.copy(), test.copy(), base_num, cat_cols)

    # Group 1: target encoding
    group_cols = ["diet_type", "gender", "physical_activity_level"]
    df_te, df_test_te = add_group_target_encoding(train, test, train[TARGET_COL], group_cols)
    te_name = "_".join(group_cols) + "_te"
    feature_sets["+group_te"] = (df_te.copy(), df_test_te.copy(), base_num + [te_name], cat_cols)

    # Group 2: group stats
    df_stats, df_test_stats = add_group_stats(df_te, df_test_te, num_cols, group_cols)
    stat_cols = [c for c in df_stats.columns if c.endswith(("_group_mean", "_group_std", "_group_z"))]
    feature_sets["+group_stats"] = (df_stats.copy(), df_test_stats.copy(), base_num + [te_name] + stat_cols, cat_cols)

    # Group 3: error cluster labels
    df_cluster = add_error_cluster_labels(df_stats, y_enc, oof_probs, num_cols, n_clusters=5)
    df_test_cluster = df_test_stats.copy()
    df_test_cluster["error_cluster"] = -1  # placeholder, will not be used in test
    feature_sets["+error_clusters"] = (df_cluster.copy(), df_test_cluster.copy(),
                                       base_num + [te_name] + stat_cols + ["error_cluster"], cat_cols)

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

    np.save(DATA_PROCESSED / "p0_ed_best_oof_preds.npy", oof_preds)
    np.save(DATA_PROCESSED / "p0_ed_best_test_preds.npy", test_preds)

    with open(LOGS_DIR / "p0_error_driven_features.json", "w") as f:
        json.dump({
            "ablation": ablation_results,
            "best_name": best_name,
            "best_cv": round(overall, 6),
            "best_per_class_recall": per_class.round(6).tolist(),
            "best_fold_scores": [round(s, 6) for s in fold_scores],
        }, f, indent=2)

    # Report
    lines = ["# P0 错误驱动特征工程报告\n"]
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
    prev_cv = 0.94989
    delta = overall - prev_cv
    lines.append(f"- **vs M4 best delta**: {delta:+.5f}\n")
    if delta >= 0.0005:
        lines.append("✅ CV 提升 ≥ 0.0005，建议生成 submission 上传。")
    elif delta > 0:
        lines.append("⚠️ CV 有提升但 < 0.0005，可上传验证但收益不确定。")
    else:
        lines.append("❌ CV 无提升，此方向效果有限。")
    (REPORTS_DIR / "p0_error_driven_features.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nReport saved to reports/p0_error_driven_features.md")


if __name__ == "__main__":
    main()
