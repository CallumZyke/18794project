# 已完成的三次 MVP 改动：结果与逐 case 差异

这三次尝试均基于同一套 **Qwen3-VL-8B-Instruct 权重**，没有训练、微调或更换模型。已接受的 ScreenSpot-Pro baseline 为 **1025/1581 = 64.8324%**；论文中的 **65.3% 尚未精确复现**，因此本报告的比较基准是本地已核验 baseline。

本报告从已完成、已冻结的预测和原始标注机械导出，重新计算 inclusive bbox 命中情况，并核对既有评测计数。case 复盘只用于结果报告，不用于选择或调整后续方法。不同实验的数据集和样本子集不同，不能把它们的百分比横向比较成 ScreenSpot-Pro 最终分数。

## 结果总表

| 改动 | 实际评估范围 | baseline | 改动后 | 变化（百分点） | 改善 / 退步 | 仅坐标变化、命中不变 | 后续范围 |
|---|---|---:|---:|---:|---:|---:|---|
| centroid-v1 | ScreenSpot-Pro 全量 1581 | 1025/1581 (64.8324%) | 1021/1581 (64.5794%) | -0.2530 | 2 / 6 | 1247 | 已完成一次 Pro 评估 |
| context-v1 | ScreenSpot-v2 dev64 | 59/64 (92.1875%) | 59/64 (92.1875%) | +0.0000 | 0 / 0 | 1 | holdout32 / Pro 未评估 |
| vote-dedup-v1-recovery1 | ScreenSpot-v2 fresh screen128 | 123/128 (96.0938%) | 121/128 (94.5312%) | -1.5625 | 2 / 4 | 10 | sealed253 / Pro 未评估 |

## 1. centroid-v1：改获胜组的最终点

保留原来的视图、候选坐标、分组和获胜组，把组内 coverage 最高成员的坐标改为该组所有坐标的算术平均，保留浮点值。它只做 CPU 后处理，**没有新增模型调用**。

全量 ScreenSpot-Pro 从 1025 降至 1021，改善 2 例、退步 6 例；这次固定尝试是负结果，没有提高最终报分。

全部 **1255** 个坐标发生变化的 case 均保存在 [JSON](../results/centroid_case_changes.json) 和 [CSV](../results/centroid_case_changes.csv)。其中两者都对 928 例、两者都错 319 例。下表列出全部 8 个正确性变化的 case：

| case ID | instruction | baseline → variant 坐标 | 正确性 |
|---|---|---|---|
| eviews_windows_20 | choose background &amp; status bar | [1072, 730] → [1074.0, 739.3333333333334] | 错 → 对 |
| excel_macos_63 | align text to the center horizontally | [476, 184] → [469.5, 179.0] | 对 → 错 |
| matlab_macos_59 | insert text box | [1278, 364] → [1273.0, 363.6666666666667] | 对 → 错 |
| matlab_macos_73 | step out | [901, 91] → [903.3333333333334, 89.66666666666667] | 对 → 错 |
| origin_windows_6 | check the x-data format | [1730, 1086] → [1723.0, 1088.0] | 对 → 错 |
| photoshop_windows_36 | select direct selection tool | [15, 532] → [17.5, 535.5] | 错 → 对 |
| vscode_macos_41 | Collapse the range of the _acc_score function. | [1478, 1208] → [1475.0, 1206.5] | 对 → 错 |
| word_macos_34 | insert the circle shape in word | [899, 262] → [893.5, 263.0] | 对 → 错 |

## 2. context-v1：增加一个较宽上下文视图

将第一个 crop 的宽、高各扩大 1.5 倍并限制在图像范围内，再用原模型预测一次。新点若支持原获胜组则保留原结果；若支持其他旧候选，则按距离、coverage、原顺序选择受支持的旧候选；没有支持或输出无效时保留原结果。新点与旧点的一致性仍用 x/y 两轴各 14 px。此方法最终选择旧候选，不直接输出新视图坐标。

实际 dev64 上额外执行了 **64 次 context 推理**。结果为 59/64 → 59/64，改善 0、退步 0，未获得命中数收益，故没有继续 holdout32 或 ScreenSpot-Pro 评估。

相同命中数不意味着坐标完全相同：实际 **1** 个最终坐标变化，两者都对 1 例、两者都错 0 例。以下列出所有坐标变化 case；完整字段见 [JSON](../results/context_case_changes.json) / [CSV](../results/context_case_changes.csv)。

| case ID | instruction | baseline → variant 坐标 | 正确性 |
|---|---|---|---|
| v2-499 | check my profile | [2284, 148] → [2301, 148] | 对 → 对（坐标变动） |

## 3. vote-dedup-v1：减少高度重合 crop 的重复投票

保留原候选和坐标分组，把 crop 间 IoU≥0.5 的关系组成连通分量；一个分量在一个坐标组内最多计一票，全图单独计票。最高票并列且包含全图组时选择全图点，否则沿用 coverage 决胜和组选点；原全图输出无法按原整数 parser 解析时保留原结果。它只改变后处理，**selector 没有新增模型调用**。

正式执行名为 `vote-dedup-v1-recovery1`，算法与原冻结版相同。最初派发曾输出含 Pro bbox 的 manifest，已在模型调用前中止，保留为不合规中止事件；recovery 使用确定性 Python 流程，不能把旧事件追溯认定为合规。

新 screen128 使用近重复簇隔离，排除了旧 dev64 触及的簇；结果为 123/128 → 121/128，改善 2、退步 4。全图 control 也是 121/128。由于固定 screen gate 要求 candidate>baseline 且 candidate≥full-only，第一项失败，执行停止；**253 条 sealed 和 ScreenSpot-Pro 没有推理或评分**。

本轮记录 475 次模型 generate：128 次全图预测 + 219 次 crop 预测 + 128 次 attention-region pass，共 347 个候选。475 不能直接当作候选个数，也不是投票方法额外调用模型的次数。

共有 **16** 个最终坐标变化，其中两者都对 10 例、两者都错 0 例。以下列出全部 6 个正确性变化的 case；其余坐标变化及完整字段见 [JSON](../results/vote_dedup_case_changes.json) / [CSV](../results/vote_dedup_case_changes.csv)。

| case ID | instruction | baseline → variant 坐标 | 正确性 |
|---|---|---|---|
| v2-119 | need some help | [985, 378] → [361, 180] | 对 → 错 |
| v2-12 | input method toolbar | [894, 516] → [878, 516] | 对 → 错 |
| v2-403 | copy the http link | [2431, 818] → [2122, 813] | 对 → 错 |
| v2-483 | view the information of book lover or not? | [139, 985] → [655, 986] | 错 → 对 |
| v2-530 | check the details of the third new | [144, 1189] → [343, 881] | 错 → 对 |
| v2-92 | open the favourites | [858, 29] → [862, 115] | 对 → 错 |

## 数据范围与导出定义

- `improved`：baseline 错、variant 对；`regressed`：baseline 对、variant 错。
- `changed_both_correct` / `changed_both_wrong`：坐标确实变化，但两者都对 / 都错。坐标按数值精确比较，不先四舍五入；整数与数值相等的浮点数视为相同。
- case 文件包含**所有最终坐标变化**，不是仅挑选改善或退步的案例。未变化的 case 不逐条导出，其总量及命中情况保留在 [summary.json](../results/summary.json)。
- JSON 保留 instruction、原数据集图片文件名、baseline/variant 坐标、原始 bbox 转换后的像素 `xyxy`、命中判定、变化类型和可复核的输入哈希；CSV 提供同样核心字段。截图未复制。
- ScreenSpot-Pro 原标注是像素 `xyxy`。ScreenSpot-v2 原标注是像素 `xywh`，导出前转换为 `[x,y,x+w,y+h]`。两者都使用包含边界的命中判定。
- `source_annotation_sha256` 是原始 annotation row 按 UTF-8、JSON sorted keys、紧凑分隔符、`ensure_ascii=False` 编码后的 SHA256。Pro 的该哈希另与 baseline 保存的 `input_sha256` 对齐。V2 同时保留已记录的图片字节 SHA256；没有经过核验的图片哈希留空。
- V2 的 `v2-N` ID 来自 desktop 后 web 的顺序，按 `(img_filename,instruction)` 保留首个唯一记录，再取零起始索引 N。case 导出逐条核对 selection、预测和标签身份。

这些 dev 子集较小、baseline 准确率较高，而且 dev64 与 screen128 的抽样/隔离规则不同；结果只适用于各自固定范围。screen scorer 在所有预测冻结后解析完整 desktop/web 标注文件以恢复原索引，然后仅对 screen IDs 评分输出。因此“sealed 未评分”不等于“其原始标注字节从未被评分进程读取”；不能把整份文件被解析解释成已经产生 sealed 分数。现有日志、claim 和输出是记录证据，没有 OS 级文件访问审计来证明绝对没有未记录的访问。

## 来源与复核

- [MVP 原仓库](https://github.com/ZJUSCL/MVP)，基线源码 commit `988ff3c61b9f7632d780ae27c83260de75b3c95f`。
- [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/tree/210e78d3844251110bff86c95835ebd37a6930fa)，revision `210e78d3844251110bff86c95835ebd37a6930fa`。
- [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c)，revision `5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c`；下载的数据卡标记为 Apache-2.0。
- 模型：Qwen3-VL-8B-Instruct，revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`；attention layer 24、最多 2 个 crop、原聚合规则为已核验 baseline 配置。

[导出脚本](../tools/export_completed_cases.py) 只读已有证据，不加载模型、不跑 GPU、不执行远端操作。原始运行日志、worker 会话、内部部署信息和截图不属于这批导出文件。复核需要保留对应备份目录结构的 evidence root；它不是本公开 case 包中的文件。

```bash
python tools/export_completed_cases.py --evidence-root <evidence-root>
python tools/export_completed_cases.py --evidence-root <evidence-root> --verify-only
```

脚本重新核对预测冻结 SHA256、原标注身份及各方法的总分、改善/退步数，然后导出结果；`--verify-only` 比较重新生成的文件字节，不覆盖已有报告。summary 内保存本次使用的证据文件 SHA256，路径名为不含主机目录的逻辑名称。
