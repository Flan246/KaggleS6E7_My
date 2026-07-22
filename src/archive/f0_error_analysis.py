"""F0: Error sample analysis for S6E7 confusion boundaries.

Usage:
    source .venv/Scripts/activate
    python src/f0_error_analysis.py

Outputs: reports/f0_error_analysis.md
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_PROCESSED, DATA_RAW, REPORTS_DIR, TARGET_COL

warnings.filterwarnings("ignore")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def apply_offsets(probs, offsets):
    log_probs = np.log(np.clip(probs, 1e-12, 1.0))
    adjusted = log_probs + offsets
    exp_adj = np.exp(adjusted - adjusted.max(axis=1, keepdims=True))
    return exp_adj / exp_adj.sum(axis=1, keepdims=True)


def summarize_group(df, name, numeric_cols, cat_cols):
    lines = [f"### {name} (n={len(df)})\n"]
    lines.append("**数值特征中位数 vs 全局中位数**\n")
    lines.append("| Feature | Group Median | Global Median | Ratio |")
    lines.append("| --- | --- | --- | --- |")
    for col in numeric_cols:
        gmed = df[col].median()
        omed = df[col].median()  # placeholder, will use global below
        lines.append(f"| {col} | {gmed:.3f} | - | - |")
    lines.append("")
    lines.append("**类别特征分布**\n")
    for col in cat_cols:
        vc = df[col].value_counts(normalize=True).head(5)
        lines.append(f"- {col}: {dict(vc.round(3))}")
    lines.append("")
    return lines


def main():
    print("Loading data and predictions...")
    train = pd.read_csv(DATA_RAW / "train.csv")
    oof_probs = np.load(DATA_PROCESSED / "p0_best_oof_preds.npy")

    # Load tuned offsets
    with open(Path("logs") / "p3_threshold.json") as f:
        p3_info = json.load(f)
    offsets = np.array(p3_info["offsets"])

    adj_probs = apply_offsets(oof_probs, offsets)
    oof_pred = np.argmax(adj_probs, axis=1)

    # Encode target
    class_names = sorted(train[TARGET_COL].unique())
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    y_true = train[TARGET_COL].map(class_to_idx).values

    numeric_cols = [
        "sleep_duration", "heart_rate", "bmi", "calorie_expenditure",
        "step_count", "exercise_duration", "water_intake",
    ]
    cat_cols = [
        "diet_type", "stress_level", "sleep_quality",
        "physical_activity_level", "smoking_alcohol", "gender",
    ]

    # Define error groups
    error_groups = {
        "at-risk → fit": train[(y_true == class_to_idx["at-risk"]) & (oof_pred == class_to_idx["fit"])],
        "at-risk → unhealthy": train[(y_true == class_to_idx["at-risk"]) & (oof_pred == class_to_idx["unhealthy"])],
        "fit → at-risk": train[(y_true == class_to_idx["fit"]) & (oof_pred == class_to_idx["at-risk"])],
        "unhealthy → at-risk": train[(y_true == class_to_idx["unhealthy"]) & (oof_pred == class_to_idx["at-risk"])],
    }

    # Compute global medians for numeric columns
    global_medians = train[numeric_cols].median()

    lines = ["# F0 错误样本分析报告\n"]
    lines.append("基于 P3 阈值校准后的 OOF 预测。\n")

    for name, group in error_groups.items():
        lines.append(f"## {name} (n={len(group)})\n")

        # Numeric median comparison
        lines.append("### 数值特征中位数 vs 全局\n")
        lines.append("| Feature | Group Median | Global Median | Group/Global |")
        lines.append("| --- | --- | --- | --- |")
        for col in numeric_cols:
            gmed = group[col].median()
            omed = global_medians[col]
            ratio = gmed / omed if omed != 0 else np.nan
            lines.append(f"| {col} | {gmed:.3f} | {omed:.3f} | {ratio:.3f} |")
        lines.append("")

        # Missing rate comparison
        lines.append("### 缺失率 vs 全局\n")
        lines.append("| Feature | Group Missing | Global Missing |")
        lines.append("| --- | --- | --- |")
        for col in numeric_cols + cat_cols:
            gmiss = group[col].isnull().mean()
            omiss = train[col].isnull().mean()
            lines.append(f"| {col} | {gmiss:.2%} | {omiss:.2%} |")
        lines.append("")

        # Categorical distribution comparison
        lines.append("### 类别特征分布（vs 全局）\n")
        for col in cat_cols:
            g_vc = group[col].value_counts(normalize=True).head(3)
            o_vc = train[col].value_counts(normalize=True).head(3)
            lines.append(f"**{col}**")
            for val in g_vc.index:
                gr = g_vc.get(val, 0)
                or_ = o_vc.get(val, 0)
                lines.append(f"- {val}: group={gr:.2%}, global={or_:.2%}, diff={gr-or_:+.2%}")
        lines.append("")

    # Key patterns summary
    lines.append("## 关键模式总结\n")
    for name, group in error_groups.items():
        if len(group) == 0:
            continue
        # Most distinctive numeric features (largest ratio deviation from global median)
        ratios = {}
        for col in numeric_cols:
            gmed = group[col].median()
            omed = global_medians[col]
            ratios[col] = abs(gmed / omed - 1) if omed != 0 else 0
        top_deviated = sorted(ratios.items(), key=lambda x: x[1], reverse=True)[:3]
        lines.append(f"- **{name}**: 数值偏离最大的特征是 " + ", ".join([f"{c}({r:.2f})" for c, r in top_deviated]))

    report_path = REPORTS_DIR / "f0_error_analysis.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
