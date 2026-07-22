# F1 特征工程报告

## 快速消融（20% holdout）

| Feature Set | Holdout Score | Features |
| --- | --- | --- |
| p0_best | 0.95007 | 26 |
| +g1_health_risk_scores | 0.94982 | 31 |
| +g2_lifestyle_consistency | 0.94975 | 36 |
| +g3_interactions | 0.94980 | 46 |

## 最优特征集全量 5-Fold CV

- **Feature set**: p0_best
- **CV Balanced Accuracy**: 0.94913
- **Per-class recall**: {'at-risk': 0.94005, 'fit': 0.94764, 'unhealthy': 0.9597}
- **Fold scores**: [0.94989, 0.95064, 0.94863, 0.94877, 0.94774]

- **vs P3 best delta**: -0.00046

下一步：进入 F3 阈值再校准。