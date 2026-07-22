# Phase 0 特征工程消融报告

## 快速消融（20% holdout）

| Feature Set | Holdout Score | Features | Per-class Recall |
| --- | --- | --- | --- |
| baseline | 0.91076 | 13 | at-risk:0.875, fit:0.921, unhealthy:0.937 |
| +missing_indicators | 0.95007 | 26 | at-risk:0.935, fit:0.949, unhealthy:0.966 |
| +numeric_interactions | 0.94985 | 34 | at-risk:0.935, fit:0.949, unhealthy:0.966 |
| +polynomial | 0.94985 | 41 | at-risk:0.935, fit:0.949, unhealthy:0.966 |
| +bins | 0.94987 | 48 | at-risk:0.935, fit:0.949, unhealthy:0.966 |
| +target_encoding | 0.94991 | 54 | at-risk:0.936, fit:0.949, unhealthy:0.965 |

## 最优特征集全量 5-Fold CV

- **Feature set**: +missing_indicators
- **CV Balanced Accuracy**: 0.94913
- **Per-class recall**: {'at-risk': 0.94005, 'fit': 0.94764, 'unhealthy': 0.9597}
- **Fold scores**: [0.94989, 0.95064, 0.94863, 0.94877, 0.94774]

- **vs baseline delta**: +0.04151

下一步：用最优特征集进入 P1 多模型集成。