"""Exploratory Data Analysis for Kaggle Playground Series S6E7.

Usage:
    source .venv/Scripts/activate
    python src/eda.py

Outputs a markdown report to reports/eda_report.md.
"""
from pathlib import Path

import pandas as pd

from config import DATA_RAW, REPORTS_DIR, SEED, TARGET_COL

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def fmt_table(rows, headers):
    """Render a simple markdown table from rows and headers."""
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def main():
    train = pd.read_csv(DATA_RAW / "train.csv")
    test = pd.read_csv(DATA_RAW / "test.csv")
    sample_sub = pd.read_csv(DATA_RAW / "sample_submission.csv")

    sections = []
    sections.append("# EDA Report: Kaggle Playground Series S6E7\n")

    # 1. Dataset sizes
    sections.append("## 1. 数据集规模\n")
    sections.append(f"- `train.csv`: {train.shape[0]:,} rows × {train.shape[1]} columns")
    sections.append(f"- `test.csv`: {test.shape[0]:,} rows × {test.shape[1]} columns")
    sections.append(f"- `sample_submission.csv`: {sample_sub.shape[0]:,} rows × {sample_sub.shape[1]} columns\n")

    # 2. Columns
    sections.append("## 2. 字段列表\n")
    sections.append("**Train:** " + ", ".join(f"`{c}`" for c in train.columns))
    sections.append("\n**Test:** " + ", ".join(f"`{c}`" for c in test.columns) + "\n")

    # 3. Data types
    sections.append("## 3. 数据类型\n")
    rows = []
    for col in train.columns:
        rows.append([col, train[col].dtype, test[col].dtype if col in test.columns else "N/A"])
    sections.append(fmt_table(rows, ["Column", "Train Dtype", "Test Dtype"]))
    sections.append("")

    # 4. Missing values
    sections.append("## 4. 缺失值\n")
    missing_train = train.isnull().sum()
    missing_test = test.isnull().sum()
    rows = []
    for col in train.columns:
        mt = missing_train.get(col, 0)
        mte = missing_test.get(col, 0)
        if mt > 0 or mte > 0:
            rows.append([
                col,
                f"{mt} ({mt / len(train):.2%})",
                f"{mte} ({mte / len(test):.2%})",
            ])
    if rows:
        sections.append(fmt_table(rows, ["Column", "Train Missing", "Test Missing"]))
    else:
        sections.append("未发现缺失值（但注意空字符串 `''` 可能存在于类别型字段中）。")
    sections.append("")

    # 5. Numeric summary
    numeric_cols = train.select_dtypes(include=["number"]).columns.tolist()
    if TARGET_COL in numeric_cols:
        numeric_cols.remove(TARGET_COL)
    sections.append("## 5. 数值特征统计\n")
    desc = train[numeric_cols].describe().T.round(3)
    rows = [[idx] + [str(v) for v in row] for idx, row in desc.iterrows()]
    sections.append(fmt_table(rows, ["Feature"] + list(desc.columns)))
    sections.append("")

    # 6. Categorical summary
    cat_cols = train.select_dtypes(include=["object", "category"]).columns.tolist()
    sections.append("## 6. 类别特征统计\n")
    for col in cat_cols:
        sections.append(f"### {col}")
        vc = train[col].value_counts().head(10)
        rows = [[k, v, f"{v / len(train):.2%}"] for k, v in vc.items()]
        sections.append(fmt_table(rows, ["Value", "Count", "Ratio"]))
        sections.append("")

    # 7. Target distribution
    if TARGET_COL in train.columns:
        sections.append(f"## 7. 目标变量 `{TARGET_COL}` 分布\n")
        vc = train[TARGET_COL].value_counts()
        rows = [[k, v, f"{v / len(train):.2%}"] for k, v in vc.items()]
        sections.append(fmt_table(rows, ["Class", "Count", "Ratio"]))
        sections.append("")

    # 8. Notes
    sections.append("## 8. 备注\n")
    sections.append("- `test.csv` 中观察到 `sleep_duration` 存在空字符串 `''`，需要作为缺失值处理。")
    sections.append("- 类别顺序可能具有语义：`fit` > `at-risk` > `unhealthy`，可考虑有序编码。")
    sections.append("- 评估指标待确认：样本提交为类别标签，初步假设为 Accuracy / Macro F1。")

    report_path = REPORTS_DIR / "eda_report.md"
    report_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"EDA report saved to: {report_path}")


if __name__ == "__main__":
    main()
