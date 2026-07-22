# Phase 2 诊断报告

## 1. CV 表现

- Overall CV Balanced Accuracy: **0.90762**
- Fold scores: [0.90781, 0.90875, 0.9087, 0.90732, 0.90551]

## 2. 各类别 Recall（OOF）

| Class | Recall |
| --- | --- |
| at-risk | 0.90043 |
| fit | 0.90569 |
| unhealthy | 0.91674 |

## 3. 混淆矩阵（OOF）

| Actual \ Predicted | at-risk | fit | unhealthy |
| --- | --- | --- | --- |
| at-risk | 533561 | 27047 | 31953 |
| fit | 3574 | 36049 | 180 |
| unhealthy | 4672 | 134 | 52918 |

## 4. 特征重要性 Top 15

| Feature | Importance |
| --- | --- |
| sleep_duration | 13181.8 |
| bmi | 11963.0 |
| water_intake | 11144.4 |
| heart_rate | 10651.4 |
| exercise_duration | 10642.2 |
| step_count | 10473.4 |
| calorie_expenditure | 10266.0 |
| stress_level | 3210.2 |
| smoking_alcohol | 2197.2 |
| sleep_quality | 1724.0 |
| diet_type | 1568.2 |
| physical_activity_level | 1508.8 |
| gender | 1469.4 |

## 5. 关键观察

- 表现最差的类别：**at-risk**（recall 0.90043）
- 表现最好的类别：**unhealthy**（recall 0.91674）
- recall 差距：0.01631
- 若 minority class（fit / unhealthy）recall 能接近 majority class，Balanced Accuracy 将显著提升。