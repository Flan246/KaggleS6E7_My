# F0 错误样本分析报告

基于 P3 阈值校准后的 OOF 预测。

## at-risk → fit (n=13820)

### 数值特征中位数 vs 全局

| Feature | Group Median | Global Median | Group/Global |
| --- | --- | --- | --- |
| sleep_duration | 7.680 | 6.990 | 1.099 |
| heart_rate | 75.100 | 75.100 | 1.000 |
| bmi | 22.560 | 22.990 | 0.981 |
| calorie_expenditure | 2345.000 | 2241.000 | 1.046 |
| step_count | 12161.500 | 8856.000 | 1.373 |
| exercise_duration | 49.600 | 39.400 | 1.259 |
| water_intake | 2.170 | 2.170 | 1.000 |

### 缺失率 vs 全局

| Feature | Group Missing | Global Missing |
| --- | --- | --- |
| sleep_duration | 31.09% | 11.01% |
| heart_rate | 1.06% | 1.14% |
| bmi | 2.64% | 2.01% |
| calorie_expenditure | 7.37% | 7.66% |
| step_count | 2.04% | 2.02% |
| exercise_duration | 0.93% | 1.00% |
| water_intake | 5.92% | 6.30% |
| diet_type | 0.93% | 1.00% |
| stress_level | 66.92% | 12.00% |
| sleep_quality | 8.48% | 8.45% |
| physical_activity_level | 16.30% | 5.31% |
| smoking_alcohol | 3.86% | 4.14% |
| gender | 2.89% | 3.10% |

### 类别特征分布（vs 全局）

**diet_type**
- non-veg: group=33.53%, global=32.91%, diff=+0.62%
- balanced: group=33.43%, global=33.21%, diff=+0.22%
- veg: group=33.04%, global=33.88%, diff=-0.83%
**stress_level**
- low: group=95.58%, global=27.62%, diff=+67.96%
- medium: group=2.34%, global=43.11%, diff=-40.77%
- high: group=2.08%, global=29.27%, diff=-27.19%
**sleep_quality**
- good: group=39.75%, global=32.55%, diff=+7.20%
- average: group=34.61%, global=33.87%, diff=+0.74%
- poor: group=25.64%, global=33.58%, diff=-7.94%
**physical_activity_level**
- active: group=99.15%, global=32.54%, diff=+66.61%
- moderate: group=0.68%, global=33.83%, diff=-33.14%
- sedentary: group=0.16%, global=33.63%, diff=-33.47%
**smoking_alcohol**
- occasional: group=40.27%, global=32.95%, diff=+7.32%
- no: group=31.17%, global=33.23%, diff=-2.06%
- yes: group=28.56%, global=33.82%, diff=-5.26%
**gender**
- male: group=35.98%, global=35.55%, diff=+0.43%
- female: group=33.08%, global=33.50%, diff=-0.42%
- other: group=30.94%, global=30.95%, diff=-0.00%

## at-risk → unhealthy (n=26318)

### 数值特征中位数 vs 全局

| Feature | Group Median | Global Median | Group/Global |
| --- | --- | --- | --- |
| sleep_duration | 5.680 | 6.990 | 0.813 |
| heart_rate | 75.100 | 75.100 | 1.000 |
| bmi | 23.410 | 22.990 | 1.018 |
| calorie_expenditure | 2240.500 | 2241.000 | 1.000 |
| step_count | 8771.000 | 8856.000 | 0.990 |
| exercise_duration | 39.000 | 39.400 | 0.990 |
| water_intake | 2.180 | 2.170 | 1.005 |

### 缺失率 vs 全局

| Feature | Group Missing | Global Missing |
| --- | --- | --- |
| sleep_duration | 56.28% | 11.01% |
| heart_rate | 1.11% | 1.14% |
| bmi | 1.23% | 2.01% |
| calorie_expenditure | 7.71% | 7.66% |
| step_count | 1.96% | 2.02% |
| exercise_duration | 0.95% | 1.00% |
| water_intake | 6.41% | 6.30% |
| diet_type | 1.05% | 1.00% |
| stress_level | 46.61% | 12.00% |
| sleep_quality | 8.35% | 8.45% |
| physical_activity_level | 5.51% | 5.31% |
| smoking_alcohol | 3.89% | 4.14% |
| gender | 3.11% | 3.10% |

### 类别特征分布（vs 全局）

**diet_type**
- balanced: group=33.77%, global=33.21%, diff=+0.56%
- veg: group=33.13%, global=33.88%, diff=-0.74%
- non-veg: group=33.10%, global=32.91%, diff=+0.19%
**stress_level**
- high: group=98.35%, global=29.27%, diff=+69.08%
- medium: group=1.06%, global=43.11%, diff=-42.05%
- low: group=0.59%, global=27.62%, diff=-27.03%
**sleep_quality**
- poor: group=42.97%, global=33.58%, diff=+9.39%
- average: group=34.62%, global=33.87%, diff=+0.76%
- good: group=22.40%, global=32.55%, diff=-10.15%
**physical_activity_level**
- moderate: group=35.83%, global=33.83%, diff=+2.01%
- sedentary: group=34.34%, global=33.63%, diff=+0.70%
- active: group=29.83%, global=32.54%, diff=-2.71%
**smoking_alcohol**
- yes: group=35.92%, global=33.82%, diff=+2.10%
- occasional: group=33.65%, global=32.95%, diff=+0.70%
- no: group=30.43%, global=33.23%, diff=-2.80%
**gender**
- male: group=35.42%, global=35.55%, diff=-0.13%
- female: group=33.21%, global=33.50%, diff=-0.29%
- other: group=31.37%, global=30.95%, diff=+0.43%

## fit → at-risk (n=1783)

### 数值特征中位数 vs 全局

| Feature | Group Median | Global Median | Group/Global |
| --- | --- | --- | --- |
| sleep_duration | 7.020 | 6.990 | 1.004 |
| heart_rate | 74.300 | 75.100 | 0.989 |
| bmi | 22.225 | 22.990 | 0.967 |
| calorie_expenditure | 2248.500 | 2241.000 | 1.003 |
| step_count | 9084.000 | 8856.000 | 1.026 |
| exercise_duration | 40.600 | 39.400 | 1.030 |
| water_intake | 2.130 | 2.170 | 0.982 |

### 缺失率 vs 全局

| Feature | Group Missing | Global Missing |
| --- | --- | --- |
| sleep_duration | 8.75% | 11.01% |
| heart_rate | 0.79% | 1.14% |
| bmi | 2.19% | 2.01% |
| calorie_expenditure | 7.23% | 7.66% |
| step_count | 2.64% | 2.02% |
| exercise_duration | 0.84% | 1.00% |
| water_intake | 5.72% | 6.30% |
| diet_type | 0.67% | 1.00% |
| stress_level | 11.33% | 12.00% |
| sleep_quality | 8.19% | 8.45% |
| physical_activity_level | 6.39% | 5.31% |
| smoking_alcohol | 3.65% | 4.14% |
| gender | 2.47% | 3.10% |

### 类别特征分布（vs 全局）

**diet_type**
- veg: group=33.65%, global=33.88%, diff=-0.22%
- balanced: group=33.20%, global=33.21%, diff=-0.01%
- non-veg: group=33.15%, global=32.91%, diff=+0.23%
**stress_level**
- medium: group=49.46%, global=43.11%, diff=+6.35%
- high: group=27.20%, global=29.27%, diff=-2.07%
- low: group=23.34%, global=27.62%, diff=-4.28%
**sleep_quality**
- average: group=35.55%, global=33.87%, diff=+1.69%
- good: group=34.94%, global=32.55%, diff=+2.39%
- poor: group=29.51%, global=33.58%, diff=-4.08%
**physical_activity_level**
- moderate: group=36.73%, global=33.83%, diff=+2.90%
- active: group=35.17%, global=32.54%, diff=+2.63%
- sedentary: group=28.10%, global=33.63%, diff=-5.53%
**smoking_alcohol**
- no: group=46.22%, global=33.23%, diff=+12.99%
- occasional: group=33.00%, global=32.95%, diff=+0.05%
- yes: group=20.78%, global=33.82%, diff=-13.04%
**gender**
- male: group=40.60%, global=35.55%, diff=+5.04%
- female: group=31.51%, global=33.50%, diff=-1.99%
- other: group=27.89%, global=30.95%, diff=-3.06%

## unhealthy → at-risk (n=1679)

### 数值特征中位数 vs 全局

| Feature | Group Median | Global Median | Group/Global |
| --- | --- | --- | --- |
| sleep_duration | 7.000 | 6.990 | 1.001 |
| heart_rate | 75.000 | 75.100 | 0.999 |
| bmi | 23.630 | 22.990 | 1.028 |
| calorie_expenditure | 2246.000 | 2241.000 | 1.002 |
| step_count | 8476.000 | 8856.000 | 0.957 |
| exercise_duration | 38.500 | 39.400 | 0.977 |
| water_intake | 2.150 | 2.170 | 0.991 |

### 缺失率 vs 全局

| Feature | Group Missing | Global Missing |
| --- | --- | --- |
| sleep_duration | 17.39% | 11.01% |
| heart_rate | 1.01% | 1.14% |
| bmi | 1.91% | 2.01% |
| calorie_expenditure | 7.27% | 7.66% |
| step_count | 2.38% | 2.02% |
| exercise_duration | 1.07% | 1.00% |
| water_intake | 5.18% | 6.30% |
| diet_type | 1.43% | 1.00% |
| stress_level | 16.56% | 12.00% |
| sleep_quality | 8.04% | 8.45% |
| physical_activity_level | 5.36% | 5.31% |
| smoking_alcohol | 4.47% | 4.14% |
| gender | 2.68% | 3.10% |

### 类别特征分布（vs 全局）

**diet_type**
- balanced: group=35.17%, global=33.21%, diff=+1.96%
- non-veg: group=33.35%, global=32.91%, diff=+0.44%
- veg: group=31.48%, global=33.88%, diff=-2.39%
**stress_level**
- medium: group=55.96%, global=43.11%, diff=+12.85%
- low: group=25.98%, global=27.62%, diff=-1.63%
- high: group=18.06%, global=29.27%, diff=-11.21%
**sleep_quality**
- average: group=34.33%, global=33.87%, diff=+0.46%
- good: group=33.48%, global=32.55%, diff=+0.93%
- poor: group=32.19%, global=33.58%, diff=-1.39%
**physical_activity_level**
- sedentary: group=38.20%, global=33.63%, diff=+4.57%
- moderate: group=36.38%, global=33.83%, diff=+2.55%
- active: group=25.42%, global=32.54%, diff=-7.12%
**smoking_alcohol**
- yes: group=43.33%, global=33.82%, diff=+9.51%
- occasional: group=31.17%, global=32.95%, diff=-1.78%
- no: group=25.50%, global=33.23%, diff=-7.73%
**gender**
- male: group=34.33%, global=35.55%, diff=-1.22%
- other: group=33.72%, global=30.95%, diff=+2.77%
- female: group=31.95%, global=33.50%, diff=-1.55%

## 关键模式总结

- **at-risk → fit**: 数值偏离最大的特征是 step_count(0.37), exercise_duration(0.26), sleep_duration(0.10)
- **at-risk → unhealthy**: 数值偏离最大的特征是 sleep_duration(0.19), bmi(0.02), exercise_duration(0.01)
- **fit → at-risk**: 数值偏离最大的特征是 bmi(0.03), exercise_duration(0.03), step_count(0.03)
- **unhealthy → at-risk**: 数值偏离最大的特征是 step_count(0.04), bmi(0.03), exercise_duration(0.02)