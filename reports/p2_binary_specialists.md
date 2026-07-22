# P2 二分类专攻模型报告

## 单模型表现

- **Multi-class LGB CV**: 0.94913
- **at-risk vs fit specialist 二分类 CV**: 0.96378
- **at-risk vs unhealthy specialist 二分类 CV**: 0.96106

## 组合后表现

- **Combined CV**: 0.94913
- **Best weights**: w_fit=0.00, w_unhealthy=0.00
- **Per-class recall**: {'at-risk': 0.94005, 'fit': 0.94764, 'unhealthy': 0.9597}

- **vs M4 best 0.94989**: -0.00076

❌ CV 无提升，此方向效果有限。