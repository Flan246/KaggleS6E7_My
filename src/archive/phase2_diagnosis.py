"""Phase 2 diagnosis for Kaggle Playground Series S6E7.

Usage:
    source .venv/Scripts/activate
    python src/phase2_diagnosis.py

Outputs a diagnostic report to reports/phase2_diagnosis.md.
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DATA_PROCESSED, DATA_RAW, LOGS_DIR, REPORTS_DIR, SEED, TARGET_COL

warnings.filterwarnings("ignore")

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def preprocess(train_df, test_df):
    y = train_df[TARGET_COL]
    X = train_df.drop(columns=[TARGET_COL, "id"])
    X_test = test_df.drop(columns=["id"])
    for col in X.columns:
        if col not in X_test.columns:
            X_test[col] = np.nan
    X_test = X_test[X.columns]
    return X, y, X_test


def build_pipeline(num_cols, cat_cols):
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
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def plot_confusion_matrix(cm, labels, path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_feature_importance(importance_df, path, top_n=20):
    plt.figure(figsize=(8, 10))
    sns.barplot(data=importance_df.head(top_n), x="importance", y="feature", palette="viridis")
    plt.title(f"Top {top_n} Feature Importances")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    print("Loading data...")
    train_df = pd.read_csv(DATA_RAW / "train.csv")
    test_df = pd.read_csv(DATA_RAW / "test.csv")
    X, y, _ = preprocess(train_df, test_df)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_preds = np.zeros((len(X), len(le.classes_)), dtype=np.float32)
    fold_scores = []
    confusion_matrices = []
    feature_importances = []

    print("Running 5-fold CV diagnosis...")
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
        cm = confusion_matrix(y_val, val_pred, labels=np.arange(len(le.classes_)))
        confusion_matrices.append(cm)

        model = pipeline.named_steps["model"]
        imp = model.feature_importances_
        feature_importances.append(imp)
        print(f"  Fold {fold}: Balanced Accuracy = {score:.5f}")

    oof_pred = np.argmax(oof_preds, axis=1)
    overall_cm = confusion_matrix(y_enc, oof_pred, labels=np.arange(len(le.classes_)))
    per_class_recall = overall_cm.diagonal() / overall_cm.sum(axis=1)

    avg_imp = np.mean(feature_importances, axis=0)
    imp_df = pd.DataFrame({
        "feature": num_cols + cat_cols,
        "importance": avg_imp,
    }).sort_values("importance", ascending=False)

    # Build report
    lines = ["# Phase 2 诊断报告\n"]
    lines.append("## 1. CV 表现\n")
    lines.append(f"- Overall CV Balanced Accuracy: **{balanced_accuracy_score(y_enc, oof_pred):.5f}**")
    lines.append(f"- Fold scores: {[round(s, 5) for s in fold_scores]}\n")

    lines.append("## 2. 各类别 Recall（OOF）\n")
    lines.append("| Class | Recall |")
    lines.append("| --- | --- |")
    for cls, rec in zip(le.classes_, per_class_recall):
        lines.append(f"| {cls} | {rec:.5f} |")
    lines.append("")

    lines.append("## 3. 混淆矩阵（OOF）\n")
    lines.append("| Actual \\ Predicted | " + " | ".join(le.classes_) + " |")
    lines.append("| " + " | ".join(["---"] * (len(le.classes_) + 1)) + " |")
    for i, cls in enumerate(le.classes_):
        row = overall_cm[i]
        lines.append(f"| {cls} | " + " | ".join(str(v) for v in row) + " |")
    lines.append("")

    lines.append("## 4. 特征重要性 Top 15\n")
    lines.append("| Feature | Importance |")
    lines.append("| --- | --- |")
    for _, row in imp_df.head(15).iterrows():
        lines.append(f"| {row['feature']} | {row['importance']:.1f} |")
    lines.append("")

    lines.append("## 5. 关键观察\n")
    worst_class = le.classes_[np.argmin(per_class_recall)]
    best_class = le.classes_[np.argmax(per_class_recall)]
    lines.append(f"- 表现最差的类别：**{worst_class}**（recall {per_class_recall.min():.5f}）")
    lines.append(f"- 表现最好的类别：**{best_class}**（recall {per_class_recall.max():.5f}）")
    lines.append(f"- recall 差距：{per_class_recall.max() - per_class_recall.min():.5f}")
    lines.append("- 若 minority class（fit / unhealthy）recall 能接近 majority class，Balanced Accuracy 将显著提升。")

    report_path = REPORTS_DIR / "phase2_diagnosis.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nDiagnosis report saved to: {report_path}")

    # Plots
    plot_confusion_matrix(overall_cm, le.classes_, REPORTS_DIR / "confusion_matrix.png")
    plot_feature_importance(imp_df, REPORTS_DIR / "feature_importance.png")
    print("Plots saved to reports/")


if __name__ == "__main__":
    main()
