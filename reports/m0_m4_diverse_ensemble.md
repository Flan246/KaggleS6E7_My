# M0-M4 多样性集成报告

## M1 单模型表现

| Model | CV | Per-class Recall | Overlap with LGB |
| --- | --- | --- | --- |
| lgb_baseline | 0.94913 | at-risk:0.940, fit:0.948, unhealthy:0.960 | 1.000 |
| catboost | 0.86773 | at-risk:0.994, fit:0.819, unhealthy:0.790 | 0.351 |
| xgb_weighted | 0.94978 | at-risk:0.937, fit:0.950, unhealthy:0.963 | 0.933 |
| mlp | 0.86455 | at-risk:0.993, fit:0.815, unhealthy:0.786 | 0.353 |
| random_forest | 0.94653 | at-risk:0.938, fit:0.947, unhealthy:0.954 | 0.887 |

## M2 选择标准

- CV >= 0.94 且 与 LGB 错误重叠率 < 0.95
- 入选模型：['xgb_weighted', 'random_forest', 'lgb_baseline']

## M3 集成结果

| Ensemble | CV | Per-class Recall |
| --- | --- | --- |
| avg_selected | 0.94940 | at-risk:0.939, fit:0.949, unhealthy:0.960 |
| weighted_selected | 0.94942 | at-risk:0.939, fit:0.949, unhealthy:0.960 |
| stacking_selected | 0.92048 | at-risk:0.972, fit:0.914, unhealthy:0.875 |

## M4 阈值校准

- 校准前最佳 CV：0.94942
- 校准后 CV：**0.94989**
- Offsets：{'at-risk': -0.24995, 'fit': 0.11532, 'unhealthy': 0.13462}

- vs P3 LGB 单模型 0.94959: +0.00030

建议提交 `submissions/m4_diverse_ensemble.csv`。