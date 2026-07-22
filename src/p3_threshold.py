"""Phase 3: Threshold optimization for multi-class Balanced Accuracy.

Uses OOF probabilities from the best LightGBM model (P0) and searches
for class offsets that maximize Balanced Accuracy.

Usage:
    source .venv/Scripts/activate
    python src/p3_threshold.py
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.preprocessing import LabelEncoder

from config import DATA_PROCESSED, DATA_RAW, LOGS_DIR, REPORTS_DIR, SEED, SUBMISSIONS_DIR, TARGET_COL

warnings.filterwarnings("ignore")

SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_oof_and_test():
    oof_preds = np.load(DATA_PROCESSED / "p0_best_oof_preds.npy")
    test_preds = np.load(DATA_PROCESSED / "p0_best_test_preds.npy")
    return oof_preds, test_preds


def apply_offsets(probs, offsets):
    """Add offsets to log-probabilities and renormalize."""
    log_probs = np.log(np.clip(probs, 1e-12, 1.0))
    adjusted = log_probs + offsets
    exp_adj = np.exp(adjusted - adjusted.max(axis=1, keepdims=True))
    return exp_adj / exp_adj.sum(axis=1, keepdims=True)


def objective(offsets, oof_probs, y_enc):
    adj_probs = apply_offsets(oof_probs, offsets)
    preds = np.argmax(adj_probs, axis=1)
    return -balanced_accuracy_score(y_enc, preds)


def main():
    print("Loading OOF and test predictions...")
    oof_preds, test_preds = load_oof_and_test()

    train = pd.read_csv(DATA_RAW / "train.csv")
    le = LabelEncoder()
    y_enc = le.fit_transform(train[TARGET_COL])

    print(f"Classes: {le.classes_}")

    # Baseline (argmax)
    base_pred = np.argmax(oof_preds, axis=1)
    base_score = balanced_accuracy_score(y_enc, base_pred)
    base_per_class = recall_score(y_enc, base_pred, average=None, labels=np.arange(len(le.classes_)))
    print(f"Baseline argmax CV: {base_score:.5f}, per-class: {base_per_class.round(4).tolist()}")

    # Optimize offsets
    print("\nSearching for optimal class offsets...")
    result = minimize(
        objective,
        x0=np.zeros(len(le.classes_)),
        args=(oof_preds, y_enc),
        method="Powell",
        options={"maxiter": 500, "disp": False},
    )
    best_offsets = result.x
    best_offsets = best_offsets - best_offsets.mean()  # center for interpretability
    print(f"Best offsets: {best_offsets.round(5).tolist()}")

    adj_oof = apply_offsets(oof_preds, best_offsets)
    adj_pred = np.argmax(adj_oof, axis=1)
    tuned_score = balanced_accuracy_score(y_enc, adj_pred)
    tuned_per_class = recall_score(y_enc, adj_pred, average=None, labels=np.arange(len(le.classes_)))
    print(f"Tuned CV: {tuned_score:.5f}, per-class: {tuned_per_class.round(4).tolist()}")

    # Apply to test
    adj_test = apply_offsets(test_preds, best_offsets)
    test_labels = le.inverse_transform(np.argmax(adj_test, axis=1))

    submission = pd.DataFrame({
        "id": pd.read_csv(DATA_RAW / "test.csv")["id"],
        TARGET_COL: test_labels,
    })
    submission_path = SUBMISSIONS_DIR / "p3_tuned_threshold.csv"
    submission.to_csv(submission_path, index=False)
    print(f"\nSubmission saved to: {submission_path}")
    print(submission.head())

    # Save logs
    with open(LOGS_DIR / "p3_threshold.json", "w") as f:
        json.dump({
            "baseline_cv": round(base_score, 6),
            "baseline_per_class_recall": base_per_class.round(6).tolist(),
            "tuned_cv": round(tuned_score, 6),
            "tuned_per_class_recall": tuned_per_class.round(6).tolist(),
            "offsets": best_offsets.round(6).tolist(),
            "delta": round(tuned_score - base_score, 6),
        }, f, indent=2)

    # Report
    lines = ["# Phase 3 阈值优化报告\n"]
    lines.append("| Method | CV | Per-class Recall |")
    lines.append("| --- | --- | --- |")
    base_recall_str = ", ".join([f"{le.classes_[i]}:{base_per_class[i]:.3f}" for i in range(len(le.classes_))])
    tuned_recall_str = ", ".join([f"{le.classes_[i]}:{tuned_per_class[i]:.3f}" for i in range(len(le.classes_))])
    lines.append(f"| Baseline argmax | {base_score:.5f} | {base_recall_str} |")
    lines.append(f"| Tuned offsets | {tuned_score:.5f} | {tuned_recall_str} |")
    lines.append("")
    lines.append(f"**Optimal offsets** (relative to baseline log-probs): {dict(zip(le.classes_, best_offsets.round(5).tolist()))}\n")
    lines.append(f"**Delta**: {tuned_score - base_score:+.5f}\n")
    if tuned_score > base_score:
        lines.append("阈值优化带来提升，建议提交 `submissions/p3_tuned_threshold.csv`。")
    else:
        lines.append("阈值优化未带来提升，建议仍使用 `submissions/p0_best_lightgbm.csv`。")
    (REPORTS_DIR / "p3_threshold.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nReport saved to reports/p3_threshold.md")


if __name__ == "__main__":
    main()
