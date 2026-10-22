# 四 GPU 固定开发实验与单候选确认

本轮使用同一 Qwen3-VL-8B-Instruct 权重，同时比较 baseline 和三个单因素变体，没有训练或微调。**以下均为 ScreenSpot-v2 结果，不是新的 ScreenSpot-Pro 报分**；已核验 Pro baseline 仍为 1025/1581 = 64.8324%，不能称为精确复现论文 65.3%。

## 固定方法与数据范围

- `marginal_coverage`：第一 crop 原样保留；第二 crop 在原候选中最大化新增覆盖的 top-attention 点，随后按原总 coverage、原稳定顺序决胜；无新增覆盖时保留原第二 crop。最终聚合的 coverage 字段仍是原总覆盖数。
- `half_crop`：ranked crop 从 1288×728 改成 644×364，测试较小上下文/较少干扰；原 2× resize 不变，不能称为提高目标放大倍率。
- `mean_head`：attention 经原 softmax 后，跨 head 的 max 改成 mean；其余候选生成与最终聚合保持原样。
- 原 prompt、attention layer 24、最多两个 crop、坐标分组阈值 14 px 和模型权重均固定。适配器不新增固定推理阶段，但 crop 去重数量可能变化，实际 generate 次数单独记录，包含 attention-region pass。

dev192 由**已见的 old64 + 已见的 new128**组成，仅用于开发筛选，不能称为新独立测试。另有 253 个未评分簇用于单候选独立确认，保持既有划分，不根据本轮结果重新抽样。四个 dev 方法的所有预测完整冻结后才统一评分。

## dev192 完整结果

| 方法 | baseline → variant | 变化（百分点） | 改善 / 退步 | 坐标变化 | 实际 generate |
|---|---:|---:|---:|---:|---:|
| baseline | 182/192 → 182/192 | +0.0000 | 0 / 0 | 0 | 731 |
| marginal_coverage | 182/192 → 183/192 | +0.5208 | 1 / 0 | 6 | 731 |
| half_crop | 182/192 → 175/192 | -3.6458 | 1 / 8 | 184 | 768 |
| mean_head | 182/192 → 182/192 | +0.0000 | 1 / 1 | 54 | 731 |

分区结果如下；baseline 是本轮同一分区实际重新运行的控制，不能套用旧轮分数。

| 方法 | old64 baseline → variant | old64 净变化 | new128 baseline → variant | new128 净变化 |
|---|---:|---:|---:|---:|
| baseline | 59/64 → 59/64 | +0 | 123/128 → 123/128 | +0 |
| marginal_coverage | 59/64 → 60/64 | +1 | 123/128 → 123/128 | +0 |
| half_crop | 59/64 → 58/64 | -1 | 123/128 → 117/128 | -6 |
| mean_head | 59/64 → 59/64 | +0 | 123/128 → 123/128 | +0 |

固定入选门槛是 dev 净收益>0、candidate≥共同 baseline 的 full-image control，且 old64/new128 分别不退步；并列依次看命中数、paired losses、实际 generate 次数、固定变体顺序。记录的 eligible variants：`marginal_coverage`；唯一进入确认的方案：`marginal_coverage`。不得在确认失败后改测第二名。

## sealed253 独立确认

终态记录为 `budget_exhausted`；sealed **未完整完成/未获准导出评分**。因此不展示 sealed 准确率、局部命中数、p 值或 case 差异，不能把不完整推理当成独立确认成功。只保留已完整冻结、评分的 dev192。

审计记录的推理完成行数：`baseline` 227/253；`marginal_coverage` 218/253。这是无正确性信息的覆盖计数，不是命中数；导出工具没有打开任何 sealed 预测或 score-label 文件。

## 相对同轮 baseline 的变化 cases

JSON/CSV 保存所有最终坐标变化，包括两者都对、两者都错的坐标移动；正文仅列正确性改变。`source_annotation_sha256` 为原始 V2 标注行的 canonical JSON SHA256，图片哈希和簇 ID 同时保留。bbox 从原像素 xywh 转成 xyxy，命中包含边界。截图未复制。

### dev / marginal_coverage

全部 6 个坐标变化：改善 1，退步 0，两者都对 4，两者都错 1。完整 [JSON](../results/four_gpu_dev_marginal_coverage_case_changes.json) / [CSV](../results/four_gpu_dev_marginal_coverage_case_changes.csv)。

| case ID | 分区 | instruction | baseline → variant 坐标 | 正确性 |
|---|---|---|---|---|
| v2-316 | old64 | add current webpage to favourites | [87, 46] → [2271, 90] | 错 → 对 |

### dev / half_crop

全部 184 个坐标变化：改善 1，退步 8，两者都对 166，两者都错 9。完整 [JSON](../results/four_gpu_dev_half_crop_case_changes.json) / [CSV](../results/four_gpu_dev_half_crop_case_changes.csv)。

| case ID | 分区 | instruction | baseline → variant 坐标 | 正确性 |
|---|---|---|---|---|
| v2-372 | old64 | close the window | [2500, 160] → [1560, 63] | 对 → 错 |
| v2-131 | new128 | check the detail of uv index | [271, 455] → [24, 441] | 对 → 错 |
| v2-119 | new128 | need some help | [985, 378] → [103, 270] | 对 → 错 |
| v2-403 | new128 | copy the http link | [2431, 818] → [1870, 817] | 对 → 错 |
| v2-483 | new128 | view the information of book lover or not? | [139, 985] → [349, 985] | 错 → 对 |
| v2-587 | new128 | select search langugage | [1548, 976] → [1485, 1121] | 对 → 错 |
| v2-81 | new128 | open videos folder | [769, 86] → [82, 85] | 对 → 错 |
| v2-234 | new128 | add images | [1053, 50] → [898, 706] | 对 → 错 |
| v2-710 | new128 | star the awesome-huggingface project | [1427, 602] → [1428, 761] | 对 → 错 |

### dev / mean_head

全部 54 个坐标变化：改善 1，退步 1，两者都对 50，两者都错 2。完整 [JSON](../results/four_gpu_dev_mean_head_case_changes.json) / [CSV](../results/four_gpu_dev_mean_head_case_changes.csv)。

| case ID | 分区 | instruction | baseline → variant 坐标 | 正确性 |
|---|---|---|---|---|
| v2-316 | old64 | add current webpage to favourites | [87, 46] → [2271, 90] | 错 → 对 |
| v2-519 | old64 | go to book marks | [1928, 43] → [188, 106] | 对 → 错 |

## 执行、来源与边界

终态：`budget_exhausted`。记录的总模型 worker GPU 时间为 3523.326 GPU·秒，预注册预算为 3600 GPU·秒；墙钟时间为 924.656 秒。GPU·秒是多 worker 生命周期求和；预留每个活动 worker 的清理预算后会提前停止，实际累计低于 3600 不等于允许继续推理。

[机器可读汇总](../results/four_gpu_summary.json) 保留各阶段原预测冻结 SHA、preregistration SHA、selection SHA、提供的独立审计报告 SHA，以及导出中实际读取的证据哈希。当前 case 包不是完整原始证据；外部读者不能仅凭哈希重新计算未发布的完整历史运行。

筛选集与确认集按已有近重复簇隔离，但不意味着所有语义相关性都被去除。标注进程会在预测完整冻结后解析完整 desktop/web 文件，以恢复原索引，仅提取当前完整阶段的 IDs 评分；这不能解释为已获得其他阶段分数，也不是 OS 级“从未读取其他字节”的保证。事后 case 导出用于结果披露，不用于改变本轮已冻结方法。

来源：[MVP](https://github.com/ZJUSCL/MVP)，原源码 commit `988ff3c61b9f7632d780ae27c83260de75b3c95f`；[ScreenSpot-v2 固定版本](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c)，数据卡标记 Apache-2.0。模型 revision、实际冻结源码和输入 revision 见机器可读汇总。

[导出工具](../tools/export_four_gpu_cases.py) 只读取完整归档和原 V2 标注，不运行模型、GPU 或远端命令，也不读取 Pro 标注。默认只导出 dev；仅在独立确认完整审计后增加 `--include-sealed`。原始日志、worker 会话、主机目录、代理和认证配置不随 case 包发布。

```bash
python tools/export_four_gpu_cases.py \
  --run-dir <completed-backup-four-gpu-directory> \
  --annotations-dir <original-screenspot-v2-annotations> \
  --audit-report <independent-score-audit.json> \
  --execution-audit <independent-execution-audit.json> --output-root .
# 独立确认完整审计后才增加 --include-sealed；使用 --verify-only 进行字节一致性复核。
```
