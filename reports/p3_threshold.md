# Phase 3 阈值优化报告

| Method | CV | Per-class Recall |
| --- | --- | --- |
| Baseline argmax | 0.94913 | at-risk:0.940, fit:0.948, unhealthy:0.960 |
| Tuned offsets | 0.94959 | at-risk:0.932, fit:0.949, unhealthy:0.967 |

**Optimal offsets** (relative to baseline log-probs): {'at-risk': -0.36927, 'fit': 0.15113, 'unhealthy': 0.21815}

**Delta**: +0.00045

阈值优化带来提升，建议提交 `submissions/p3_tuned_threshold.csv`。