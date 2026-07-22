# P1 伪标签 / 自训练报告

## 不同置信度阈值结果

| Threshold | Total Pseudo | Balanced Pseudo | CV | Per-class Recall |
| --- | --- | --- | --- | --- |
| 0.90 | 195935 | 15000 | 0.90634 | at-risk:0.912, fit:0.897, unhealthy:0.911 |
| 0.93 | 161095 | 15000 | 0.90673 | at-risk:0.913, fit:0.897, unhealthy:0.911 |
| 0.95 | 114957 | 15000 | 0.90786 | at-risk:0.914, fit:0.899, unhealthy:0.911 |
| 0.97 | 61800 | 15000 | 0.90759 | at-risk:0.914, fit:0.898, unhealthy:0.911 |

## 最佳设置

- **Threshold**: 0.95
- **CV before calibration**: 0.90786
- **CV after calibration**: 0.91042
- **Per-class recall**: {'at-risk': 0.87304, 'fit': 0.92491, 'unhealthy': 0.93332}

- **vs M4 best 0.94989**: -0.03947

❌ 伪标签未带来提升，仍使用 `submissions/m4_diverse_ensemble.csv` 或 `p3_tuned_threshold.csv`。