# EDA Report: Kaggle Playground Series S6E7

## 1. 数据集规模

- `train.csv`: 690,088 rows × 15 columns
- `test.csv`: 295,753 rows × 14 columns
- `sample_submission.csv`: 295,753 rows × 2 columns

## 2. 字段列表

**Train:** `id`, `health_condition`, `sleep_duration`, `heart_rate`, `bmi`, `calorie_expenditure`, `step_count`, `exercise_duration`, `water_intake`, `diet_type`, `stress_level`, `sleep_quality`, `physical_activity_level`, `smoking_alcohol`, `gender`

**Test:** `id`, `sleep_duration`, `heart_rate`, `bmi`, `calorie_expenditure`, `step_count`, `exercise_duration`, `water_intake`, `diet_type`, `stress_level`, `sleep_quality`, `physical_activity_level`, `smoking_alcohol`, `gender`

## 3. 数据类型

| Column | Train Dtype | Test Dtype |
| --- | --- | --- |
| id | int64 | int64 |
| health_condition | str | N/A |
| sleep_duration | float64 | float64 |
| heart_rate | float64 | float64 |
| bmi | float64 | float64 |
| calorie_expenditure | float64 | float64 |
| step_count | float64 | float64 |
| exercise_duration | float64 | float64 |
| water_intake | float64 | float64 |
| diet_type | str | str |
| stress_level | str | str |
| sleep_quality | str | str |
| physical_activity_level | str | str |
| smoking_alcohol | str | str |
| gender | str | str |

## 4. 缺失值

| Column | Train Missing | Test Missing |
| --- | --- | --- |
| sleep_duration | 75999 (11.01%) | 32571 (11.01%) |
| heart_rate | 7833 (1.14%) | 3357 (1.14%) |
| bmi | 13898 (2.01%) | 5956 (2.01%) |
| calorie_expenditure | 52853 (7.66%) | 22652 (7.66%) |
| step_count | 13916 (2.02%) | 5964 (2.02%) |
| exercise_duration | 6901 (1.00%) | 2958 (1.00%) |
| water_intake | 43477 (6.30%) | 18633 (6.30%) |
| diet_type | 6901 (1.00%) | 2958 (1.00%) |
| stress_level | 82811 (12.00%) | 35490 (12.00%) |
| sleep_quality | 58331 (8.45%) | 24999 (8.45%) |
| physical_activity_level | 36621 (5.31%) | 15695 (5.31%) |
| smoking_alcohol | 28582 (4.14%) | 12249 (4.14%) |
| gender | 21373 (3.10%) | 9160 (3.10%) |

## 5. 数值特征统计

| Feature | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| id | 690088.0 | 345043.5 | 199211.391 | 0.0 | 172521.75 | 345043.5 | 517565.25 | 690087.0 |
| sleep_duration | 614089.0 | 6.993 | 1.215 | 3.0 | 6.16 | 6.99 | 7.81 | 10.0 |
| heart_rate | 682255.0 | 75.097 | 8.175 | 50.0 | 69.4 | 75.1 | 80.7 | 107.7 |
| bmi | 676190.0 | 22.985 | 2.482 | 16.0 | 21.32 | 22.99 | 24.66 | 34.82 |
| calorie_expenditure | 637235.0 | 2226.085 | 347.532 | 1200.0 | 2053.0 | 2241.0 | 2456.0 | 3580.0 |
| step_count | 676172.0 | 8615.953 | 3929.4 | 1002.0 | 5389.0 | 8856.0 | 12114.0 | 14999.0 |
| exercise_duration | 683187.0 | 38.751 | 14.742 | 0.0 | 29.2 | 39.4 | 49.4 | 99.8 |
| water_intake | 646611.0 | 2.189 | 0.518 | 0.5 | 1.84 | 2.17 | 2.5 | 4.72 |

## 6. 类别特征统计

### health_condition
| Value | Count | Ratio |
| --- | --- | --- |
| at-risk | 592561 | 85.87% |
| unhealthy | 57724 | 8.36% |
| fit | 39803 | 5.77% |

### diet_type
| Value | Count | Ratio |
| --- | --- | --- |
| veg | 231432 | 33.54% |
| balanced | 226888 | 32.88% |
| non-veg | 224867 | 32.59% |

### stress_level
| Value | Count | Ratio |
| --- | --- | --- |
| medium | 261819 | 37.94% |
| high | 177750 | 25.76% |
| low | 167708 | 24.30% |

### sleep_quality
| Value | Count | Ratio |
| --- | --- | --- |
| average | 213948 | 31.00% |
| poor | 212166 | 30.74% |
| good | 205643 | 29.80% |

### physical_activity_level
| Value | Count | Ratio |
| --- | --- | --- |
| moderate | 221041 | 32.03% |
| sedentary | 219784 | 31.85% |
| active | 212642 | 30.81% |

### smoking_alcohol
| Value | Count | Ratio |
| --- | --- | --- |
| yes | 223730 | 32.42% |
| no | 219791 | 31.85% |
| occasional | 217985 | 31.59% |

### gender
| Value | Count | Ratio |
| --- | --- | --- |
| male | 237756 | 34.45% |
| female | 224016 | 32.46% |
| other | 206943 | 29.99% |

## 7. 目标变量 `health_condition` 分布

| Class | Count | Ratio |
| --- | --- | --- |
| at-risk | 592561 | 85.87% |
| unhealthy | 57724 | 8.36% |
| fit | 39803 | 5.77% |

## 8. 备注

- `test.csv` 中观察到 `sleep_duration` 存在空字符串 `''`，需要作为缺失值处理。
- 类别顺序可能具有语义：`fit` > `at-risk` > `unhealthy`，可考虑有序编码。
- 评估指标待确认：样本提交为类别标签，初步假设为 Accuracy / Macro F1。