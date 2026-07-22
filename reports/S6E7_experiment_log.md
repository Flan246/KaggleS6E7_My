# S6E7 实验记录与复盘

## 1. 比赛基本信息

- **比赛名称**: Kaggle Playground Series - Season 6, Episode 7
- **赛题**: Predicting Student Health Risk
- **任务类型**: 多分类（3 类）
- **目标变量**: `health_condition`（at-risk / unhealthy / fit）
- **评估指标**: Balanced Accuracy（三类别 recall 的宏平均）
- **数据规模**: train 690,088 行 × 15 列；test 295,753 行 × 14 列
- **最终成绩**:
  - CV Balanced Accuracy: **0.94959**
  - LB Balanced Accuracy: **0.94988**
  - 排名: **782 / 2363**（约前 33%）
  - 与榜首差距: 约 0.003

## 2. 数据理解与评估指标

### 2.1 特征列表

**数值特征（7 个）**:
- `sleep_duration`, `heart_rate`, `bmi`, `calorie_expenditure`, `step_count`, `exercise_duration`, `water_intake`

**类别特征（6 个）**:
- `diet_type`, `stress_level`, `sleep_quality`, `physical_activity_level`, `smoking_alcohol`, `gender`

### 2.2 目标分布

| Class | Count | Ratio |
| --- | --- | --- |
| at-risk | 592,561 | 85.87% |
| unhealthy | 57,724 | 8.36% |
| fit | 39,803 | 5.77% |

### 2.3 关键数据观察

- 类别极度不平衡，`at-risk` 是绝对多数类
- 多数数值特征存在 1%–12% 的缺失值
- 缺失值模式本身具有很强的预测信号

## 3. 特征工程记录

### ✅ 有效的特征

| 特征组 | CV delta | 说明 |
| --- | --- | --- |
| 缺失值指示器 | **+0.0415** | 每个原始特征是否缺失；最大收益来源 |

### ❌ 无效的特征

| 特征组 | CV delta | 说明 |
| --- | --- | --- |
| 健康/风险综合评分 | -0.00025 | `sleep_deficiency_score`, `healthy_lifestyle_score` 等 |
| 生活方式一致性特征 | -0.00032 | `active_low_step`, `sedentary_high_calorie` 等 |
| BMI/Stress/Activity 交互 | -0.00027 | `bmi_x_activity`, `stress_x_sleep` 等 |
| 子空间目标编码 | -0.0003 | `diet_type × gender × physical_activity_level` |
| 子空间统计特征 | -0.00109 | group mean/std/z-score |
| 高置信度错误聚类 | 0 | KMeans 聚类标签 |

### 结论

- 当前 26 维特征（baseline + missing indicators）已接近树模型天花板
- 规则式、组合式、子空间式特征均无法带来泛化提升
- 进一步增益需要跳出当前特征空间或引入完全不同的模型架构

## 4. 模型实验记录

### 4.1 单模型

| 模型 | CV | at-risk recall | fit recall | unhealthy recall |
| --- | --- | --- | --- | --- |
| LightGBM baseline | 0.94913 | 0.94005 | 0.94764 | 0.95971 |
| XGBoost weighted | 0.94978 | 0.93684 | 0.94985 | 0.96265 |
| Random Forest | 0.94653 | 0.93845 | 0.94701 | 0.95413 |
| CatBoost | 0.86773 | 0.99381 | 0.81941 | 0.78998 |
| MLP | 0.86455 | 0.99310 | 0.81451 | 0.78605 |

### 4.2 集成尝试

| 集成方式 | CV | 结论 |
| --- | --- | --- |
| LGB + XGB + RF 平均 | 0.94940 | 无提升 |
| LGB + XGB + RF 加权 | 0.94942 | 无提升 |
| Stacking (LR) | 0.92048 | 严重过拟合 |
| 加权 + 阈值校准 | 0.94990 | CV 微涨，LB 未涨 |

### 4.3 阈值/后处理

| 方法 | CV | 说明 |
| --- | --- | --- |
| argmax | 0.94913 | baseline |
| 类偏移校准 | **0.94959** | 降低 at-risk 阈值，提升 minority class recall |

### 4.4 其他尝试

| 方法 | CV | 结论 |
| --- | --- | --- |
| 伪标签 / 自训练 | 0.90786 | 严重失败；test 分布偏移导致伪标签噪声大 |
| 二分类 specialists | 0.94913 | 无提升；specialist 信息已被多分类模型覆盖 |
| Optuna 超参搜索 | 未跑完 | 前 5 trial 最佳 0.94947，与 baseline 持平 |

## 5. 瓶颈分析与决策过程

### 5.1 瓶颈诊断

1. **不是过拟合**: CV-LB gap ≈ 0，验证策略可靠
2. **存在轻微分布偏移**: `gender` 和 `physical_activity_level` 在 train/test 间统计显著差异
3. **主要瓶颈在特征表达**: 当前特征已让树模型接近天花板
4. **次要瓶颈在模型互补性**: XGB/LGB/RF 错误模式高度重叠

### 5.2 决策过程

- P0 特征工程取得最大收益后，继续加特征均无效
- 模型融合无法突破天花板
- 伪标签、二分类 specialists 等方向验证失败
- 最终决定停止优化，整理实验记录

## 6. 最终方案与提交文件

### 6.1 最终方案

```
特征: 7 数值 + 6 类别 + 13 缺失值指示器 = 26 维
模型: LightGBM (n_estimators=1000, learning_rate=0.05, num_leaves=31)
CV: 5-Fold Stratified
类别权重: class_weight="balanced"
后处理: 类别偏移校准
最优偏移: at-risk=-0.369, fit=+0.151, unhealthy=+0.218
```

### 6.2 提交文件

- **最终提交**: `submissions/final_submission.csv`
- **复现脚本**: `src/final_pipeline.py`
- **历史最佳 LB**: `submissions/p3_tuned_threshold.csv` (LB 0.94988)

### 6.3 复现命令

```bash
source .venv/Scripts/activate
python src/final_pipeline.py
```

## 7. 经验总结

### ✅ 做什么有效

1. **先做 EDA，理解缺失值模式**: 缺失值指示器带来最大收益
2. **用 Balanced Accuracy 评估，关注 per-class recall**: 不平衡数据不能只看 overall accuracy
3. **快速消融验证**: 用 holdout 快速筛选特征方向，再用 5-Fold CV 确认
4. **CV-LB gap 稳定后再大量投入**: 本次 gap ≈ 0，说明验证可靠

### ❌ 做什么无效

1. **盲目加规则式特征**: 树模型大概率已自动学到
2. **模型融合不看错误重叠率**: 弱模型会拖后腿
3. **伪标签不看分布偏移**: 导致严重失败
4. **在天花板附近反复微调**: 收益趋近于 0

### 💡 下次比赛注意

- 缺失值模式应作为首要探索方向
- 模型融合前先评估单模型强度和多样性
- 伪标签/自训练前先检查 train/test 分布一致性
- 遇到天花板时，要么引入完全不同的模型架构（如深度学习），要么接受结果并转向下一个比赛

## 8. 可改进方向（给未来自己）

1. **深度学习模型**: TabNet / FT-Transformer / 认真调参的 MLP
2. **大规模集成**: 训练几十个 diverse 模型做 stacking
3. **外部数据**: 本次明确排除，但往往是 Playground 比赛的关键
4. **对抗验证**: 针对 train/test 分布偏移设计特征或验证策略
5. **AutoFE 工具**: 如 AutoGluon、Featuretools 自动探索高阶特征

## 9. 项目文件结构

```
KaggleS6E7/
├── data/
│   ├── raw/                  # train.csv, test.csv, sample_submission.csv
│   └── processed/            # OOF / test predictions
├── logs/                     # CV scores and experiment logs
├── notebooks/
│   └── S6E7_review.ipynb     # 复盘 notebook
├── reports/                  # EDA reports and figures
├── src/
│   ├── config.py             # Configuration
│   ├── eda.py                # EDA script
│   ├── baseline.py           # Baseline model
│   ├── p0_feature_engineering.py  # Missing indicator feature engineering
│   ├── p3_threshold.py       # Threshold calibration
│   ├── m0_m4_diverse_ensemble.py  # Ensemble experiments
│   ├── bottleneck_analysis.py     # Bottleneck analysis
│   └── final_pipeline.py     # Reproducible final pipeline
└── submissions/              # All submission files
```

---

*记录时间: 2026-07-21*
