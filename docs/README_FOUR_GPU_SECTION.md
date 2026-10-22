## 四 GPU 固定开发实验

使用同一 8B 模型，比较第二 crop 新增覆盖、较小 crop 上下文、mean-head attention 三个固定变体。dev192 是已见开发数据，独立确认只允许唯一入选方案。

| 方法 | baseline → variant | 变化（百分点） | 改善 / 退步 | 坐标变化 | 实际 generate |
|---|---:|---:|---:|---:|---:|
| baseline | 182/192 → 182/192 | +0.0000 | 0 / 0 | 0 | 731 |
| marginal_coverage | 182/192 → 183/192 | +0.5208 | 1 / 0 | 6 | 731 |
| half_crop | 182/192 → 175/192 | -3.6458 | 1 / 8 | 184 | 768 |
| mean_head | 182/192 → 182/192 | +0.0000 | 1 / 1 | 54 | 731 |

唯一入选方案：`marginal_coverage`。sealed253 未完整完成，不报告部分准确率或确认成功。 **这些都是 ScreenSpot-v2 结果；没有新的 ScreenSpot-Pro 报分。** [方法、分区结果和全部变化 cases](docs/FOUR_GPU_EXPERIMENT.md)。
