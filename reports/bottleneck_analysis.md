# S6E7 模型瓶颈期整体分析报告

## B0 现状复盘

| 尝试 | CV | LB | CV delta | LB delta | 结论 |
| --- | --- | --- | --- | --- | --- |
| Baseline LGB | 0.90762 | 0.90280 | +0.00000 | +0.00000 | 有效 |
| P0 +missing_indicators | 0.94913 | 未提交 | +0.04151 | - | 有效 |
| P3 阈值校准 | 0.94959 | 0.94988 | +0.04197 | +0.04708 | 有效 |
| F1 规则式特征 | 0.94913 | 未提交 | +0.04151 | - | 无效/微负 |
| M4 多样性集成 | 0.94989 | 0.94986 | +0.04227 | +0.04706 | 有效 |

**观察**：CV-LB 高度一致，没有明显过拟合；主要收益来自 missing indicators；后续特征/模型融合均未显著提升。

## B1 误差结构分析

### 按预测置信度分层

| confidence_range   |      n |   n_correct |   n_error |   error_rate |   pct_of_data |
|:-------------------|-------:|------------:|----------:|-------------:|--------------:|
| [0.00, 0.50)       |   2018 |         877 |      1141 |    0.565411  |    0.00292426 |
| [0.50, 0.70)       |  17024 |        8376 |      8648 |    0.507989  |    0.0246693  |
| [0.70, 0.85)       |  54807 |       42544 |     12263 |    0.223749  |    0.0794203  |
| [0.85, 0.95)       | 409590 |      390725 |     18865 |    0.0460583 |    0.593533   |
| [0.95, 1.00)       | 206649 |      203136 |      3513 |    0.0169998 |    0.299453   |

- 高置信度错误（>0.85）占全部样本：3.24% (22,378 例）
- 这些错误中，实际类别分布：{0: 19528, 1: 1528, 2: 1322}

### 错误率最高的类别子空间（Top 15）

| subspace                         |      n |   error_rate |   pct_of_data |
|:---------------------------------|-------:|-------------:|--------------:|
| physical_activity_level=active   | 212642 |    0.0958136 |      0.308138 |
| stress_level=high                | 177750 |    0.0843994 |      0.257576 |
| sleep_quality=poor               | 212166 |    0.0701715 |      0.307448 |
| smoking_alcohol=occasional       | 217985 |    0.069936  |      0.31588  |
| diet_type=balanced               | 226888 |    0.0651819 |      0.328781 |
| gender=male                      | 237756 |    0.0650751 |      0.34453  |
| sleep_quality=average            | 213948 |    0.0649878 |      0.31003  |
| gender=other                     | 206943 |    0.0648778 |      0.299879 |
| diet_type=non-veg                | 224867 |    0.0648561 |      0.325853 |
| gender=female                    | 224016 |    0.0632857 |      0.324619 |
| smoking_alcohol=yes              | 223730 |    0.0631699 |      0.324205 |
| diet_type=veg                    | 231432 |    0.0630941 |      0.335366 |
| smoking_alcohol=no               | 219791 |    0.0604165 |      0.318497 |
| sleep_quality=good               | 205643 |    0.0579986 |      0.297995 |
| physical_activity_level=moderate | 221041 |    0.0462584 |      0.320308 |

## B2 特征天花板诊断

### 当前特征重要性 Top 20

| feature                         |   importance |
|:--------------------------------|-------------:|
| sleep_duration                  |        12601 |
| bmi                             |        11577 |
| water_intake                    |        10308 |
| calorie_expenditure             |         9981 |
| exercise_duration               |         9846 |
| step_count                      |         9805 |
| heart_rate                      |         9575 |
| stress_level                    |         3030 |
| smoking_alcohol                 |         1806 |
| sleep_quality                   |         1604 |
| stress_level_missing            |         1525 |
| physical_activity_level         |         1403 |
| gender                          |         1365 |
| diet_type                       |         1344 |
| sleep_duration_missing          |          843 |
| physical_activity_level_missing |          580 |
| calorie_expenditure_missing     |          469 |
| sleep_quality_missing           |          424 |
| water_intake_missing            |          365 |
| smoking_alcohol_missing         |          331 |

- Top 5 特征重要性占比：60.35%
- Top 10 特征重要性占比：89.04%
- 特征总数：26
- 重要性 < 1% 的特征数：12

## B3 模型天花板诊断

### 不同模型家族表现

| Model | CV | at-risk recall | fit recall | unhealthy recall |
| --- | --- | --- | --- | --- |
| lgb_baseline | 0.94913 | 0.9400 | 0.9476 | 0.9597 |
| catboost | 0.86773 | 0.9938 | 0.8194 | 0.7900 |
| xgb_weighted | 0.94978 | 0.9368 | 0.9499 | 0.9627 |
| mlp | 0.86455 | 0.9931 | 0.8145 | 0.7861 |
| random_forest | 0.94653 | 0.9384 | 0.9470 | 0.9541 |

**观察**：

- XGB weighted 在 minority class 上表现最好（fit 0.9499, unhealthy 0.9626）
- LGB 在 at-risk 上表现最好（0.9400）
- 集成仅微幅提升，说明模型间互补性不足

### Train/Test 分布偏移

| feature                 | test   |     statistic |       pvalue | shift   |
|:------------------------|:-------|--------------:|-------------:|:--------|
| sleep_duration          | KS     |    0.00179137 | 0.594842     | no      |
| heart_rate              | KS     |    0.00199888 | 0.38629      | no      |
| bmi                     | KS     |    0.00112545 | 0.959105     | no      |
| calorie_expenditure     | KS     |    0.00168027 | 0.652375     | no      |
| step_count              | KS     |    0.00234711 | 0.21339      | no      |
| exercise_duration       | KS     |    0.00164753 | 0.633504     | no      |
| water_intake            | KS     |    0.00335535 | 0.0252988    | no      |
| diet_type               | Chi2   |    0.649485   | 0.722713     | no      |
| stress_level            | Chi2   |    2.2029     | 0.332388     | no      |
| sleep_quality           | Chi2   |    2.4781     | 0.289659     | no      |
| physical_activity_level | Chi2   |   81.542      | 1.96505e-18  | yes     |
| smoking_alcohol         | Chi2   |    4.29404    | 0.116832     | no      |
| gender                  | Chi2   | 1420.97       | 2.75632e-309 | yes     |

## B4 瓶颈诊断结论与推荐方向

### 瓶颈诊断结论

1. **不是过拟合**：CV-LB gap 几乎为 0，验证可靠。
2. **存在轻微分布偏移**：`gender` 和 `physical_activity_level` 在 train/test 间有统计显著差异（Chi2 p-value 极低），但 effect size 需要进一步评估。这可能是抽样波动，也可能影响边界泛化。
3. **主要瓶颈在『特征表达能力』**：当前特征（即使是 missing indicators）已让树模型接近天花板；简单规则式交互无法带来增量。
4. **次要瓶颈在『模型互补性』**：XGB/LGB/RF 错误模式高度重叠，融合边际收益递减。

### 推荐方向（按预期收益 / 可验证性排序）

**方向 1：错误驱动的高级特征工程（首推）**
- 假设：高置信度错误样本集中在特定子空间，通过 group-wise 统计特征 / embedding / auto-interaction 可以捕捉当前模型忽略的模式。
- 验证：用 KMeans/DBSCAN 对高置信度错误样本聚类，生成聚类标签作为特征；或按 diet_type×gender×physical_activity 分组做目标编码 / 统计特征。
- 预期：最好 +0.002~0.004，最坏 0，最可能 +0.001~0.002。
- 风险：可能冗余，需严格防泄漏。

**方向 2：伪标签 / 自训练**
- 假设：test 集有近 30 万样本，利用当前最优模型对其打高质量伪标签后加入训练，可扩充数据并提升边界泛化。
- 验证：只对高置信度（如 >0.95）test 样本打伪标签，按类别平衡采样加入训练。
- 预期：最好 +0.001~0.003，最坏 -0.001（引入噪声），最可能 +0.0005~0.0015。
- 风险：伪标签错误会放大模型偏见。

**方向 3：二分类专攻模型 + 组合**
- 假设：把三分类拆解为 at-risk vs fit、at-risk vs unhealthy 两个二分类问题，分别优化决策边界，再组合。
- 验证：训练两个二分类 LGB/XGB，评估各自在对应边界上的表现，用 OOF 概率组合。
- 预期：最好 +0.001~0.003，最坏 0，最可能 +0.001。
- 风险：组合策略复杂，可能过拟合。

**方向 4：对抗验证 + 分布偏移感知特征**
- 假设：train/test 在 gender 和 physical_activity_level 上存在统计显著差异，通过 adversarial validation 识别对分布偏移敏感的特征，或加入 stratified group-aware 特征可提升泛化。
- 验证：训练一个二分类器区分 train/test，看哪些特征最容易泄露分布信息；据此调整验证策略或构造 group-wise 特征。
- 预期：最好 +0.001~0.002，最坏 0，最可能 +0.0005。
- 风险：差异可能只是抽样波动，收益不确定。

### 如果只能选一个方向

**选方向 1（错误驱动的高级特征工程）**。因为：
- 当前 CV 0.94989 已接近树模型在当前特征上的上限
- 高置信度错误样本存在可识别的子空间模式（active / high stress / poor sleep 等子空间错误率显著更高）
- 不需要额外数据，验证周期可控
- 同时也可以并行验证方向 4（对抗验证），因为 train/test 分布差异可能解释了为什么某些尝试在 CV 上好看但 LB 不涨
