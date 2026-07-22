# P0 错误驱动特征工程报告

## 快速消融（20% holdout）

| Feature Set | Holdout Score | Features |
| --- | --- | --- |
| p0_best | 0.95007 | 26 |
| +group_te | 0.95004 | 27 |
| +group_stats | 0.95009 | 48 |
| +error_clusters | 0.95007 | 49 |

## 最优特征集全量 5-Fold CV

- **Feature set**: +group_stats
- **CV Balanced Accuracy**: 0.94880
- **Per-class recall**: {'at-risk': 0.94077, 'fit': 0.94709, 'unhealthy': 0.95854}
- **Fold scores**: [0.94947, 0.95056, 0.94859, 0.94841, 0.94697]

- **vs M4 best delta**: -0.00109

❌ CV 无提升，此方向效果有限。