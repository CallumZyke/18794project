# colab-sdpa-repro：第二环境独立复现与单视角分析

> 创建日期：2026-10-22
> 最后更新：2026-10-22
> 版本：1.0

在与已接受 baseline **不同的硬件和注意力实现**上，用同一份 MVP 上游代码、同一 Qwen3-VL-8B-Instruct 权重重新跑 ScreenSpot-Pro 全部 1581 条，并做单视角 / 分类描述性分析和逐条一致性对比。**没有训练、微调或改动 MVP 算法**；本目录不提出新方法，所有分析都是对已完成预测的事后描述，不用于选择方法或参数。

## 结论

| 项目 | 结果 |
|---|---|
| MVP 最终（K=2） | **1025/1581 = 64.83%**，与已接受 baseline 的命中总数相同 |
| 单视角（全图那一次预测） | **864/1581 = 54.65%** |
| oracle（全图或任一 crop 命中） | 1114/1581 = 70.46% |
| 与已接受 baseline 的逐条一致性 | 公开的 1255 条中 609 条最终坐标不同（中位位移 3 px），**对错不同至少 48 条**，正反向抵消 |

总数相同**不代表逐条相同**。换硬件和注意力实现后，约 3% 的 case 对错翻转。以这个规模估计，单次运行之间存在约 ±16～24 条的数值噪声；改动带来的几条差异需要放在这个背景下判断。这是一组环境之间的观察，不是正式的方差估计。

## 运行环境（与已接受 baseline 的差别）

| 项目 | 已接受 baseline | 本次 |
|---|---|---|
| 硬件 | H100，两卡 `torch.distributed` | Google Colab A100 40GB，单卡（`--nproc_per_node=1`） |
| 注意力实现 | `flash_attention_2` | `sdpa`（把上游脚本里写死的 `flash_attention_2` 字符串替换为 `sdpa`，不装 flash-attn） |
| transformers | 4.57.1 | 4.57.1 |
| 调用方式 | 一次跑完 | 每个应用单独调用一次上游脚本（26 次），便于断点续跑 |
| 运行时间 | — | 2026-10-21 23:58 至 10-22 约 03:35 EDT，推理合计 12810 s（3.56 h），见 [timing.csv](results/timing.csv) |

上游推理代码、参数与已接受 baseline 相同：MVP commit `988ff3c61b9f7632d780ae27c83260de75b3c95f`，`--attn_layer 24 --target_token_id "," --max_inferences 2 --batch_size 1`。

**revision 说明**：运行时按 Hugging Face `main` 下载，没有记录当时的 revision。2026-10-22 事后查询，模型 `main` 为 `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`、ScreenSpot-Pro `main` 为 `210e78d3844251110bff86c95835ebd37a6930fa`、MVP `master` 为上述 commit，均与 [SOURCE_MANIFEST.json](../../SOURCE_MANIFEST.json) 固定值一致；运行时版本由此推断，没有直接记录。

## 分类结果（单视角 / MVP / oracle，%）

| 类别 | n | 单视角 | MVP | oracle | MVP README（单视角 / MVP） |
|---|---:|---:|---:|---:|---|
| CAD | 261 | 47.89 | 62.45 | 68.20 | 49.0 / 61.3 |
| Creative | 341 | 48.09 | 57.77 | 64.52 | 49.1 / 60.2 |
| Dev | 299 | 53.18 | 62.88 | 67.22 | 52.8 / 61.5 |
| OS | 196 | 51.02 | 65.31 | 71.94 | 50.5 / 62.8 |
| Office | 230 | 74.35 | 81.74 | 86.52 | 75.2 / 82.6 |
| Scientific | 254 | 57.09 | 63.39 | 68.90 | 56.7 / 67.3 |
| **Overall** | **1581** | **54.65** | **64.83** | **70.46** | **55.0 / 65.3** |

| 拆分 | n | 单视角 | MVP | oracle |
|---|---:|---:|---:|---:|
| icon | 604 | 24.67 | 38.41 | 46.19 |
| text | 977 | 73.18 | 81.17 | 85.47 |
| 目标面积 < 0.05% 截图 | 929 | 38.11 | 51.67 | 58.02 |
| 0.05%–0.2% | 597 | 77.22 | 83.42 | 87.60 |
| > 0.2% | 55 | 89.09 | 85.45 | 94.55 |

单视角 → MVP：错→对 204 条，对→错 43 条；oracle 命中但 MVP 未命中 89 条（5.63%）。目标面积按 `bbox 面积 / 截图面积` 计算，分桶阈值是描述用的固定值，没有调参。

## 逐条一致性的范围与限制

- 仓库公开文件中，逐 case 的 baseline 坐标只有 centroid-v1 导出的 **1255 条**（centroid 改变了坐标的 case）。这 1255 条不是随机抽样。
- 这 1255 条中：最终坐标相同 646、不同 609；两边都对 910、都错 313、只有 baseline 对 24、只有本次对 8。位移中位数 3 px，p90 22 px，最大 2532 px。
- 其余 326 条仓库只公开计数（baseline 对 91），本次对 107，至少 16 条对错不同。"至少 48 条"即 24 + 8 + 16 的下界。
- 完整逐条对比需要已接受 baseline 的 `rank-000/001.jsonl`，它们不在公开仓库中。
- 对错翻转的 32 条明细在 [baseline_comparison.json](results/baseline_comparison.json) 的 `flipped_cases`。

## 文件

| 路径 | 内容 |
|---|---|
| `scripts/` | 实际执行的 Colab CLI 脚本：`cli_setup.py`（装依赖、替换注意力实现）、`cli_download.py` / `cli_fetch_images.py`（Hugging Face 限流 429 时重试下载）、`cli_run.py`（逐应用调用上游脚本）、`monitor_run.sh`（本地轮询与下载结果） |
| `export_predictions.py` | 把 26 个原始结果 JSON 整理为 `results/predictions.jsonl`，并记录原始文件 SHA256 |
| `analyze.py` | 由 bbox 重算命中（包含边界），输出 `results/analysis_summary.json` |
| `compare_with_baseline.py` | 与仓库 `results/` 中的 baseline 坐标逐条对比，输出 `results/baseline_comparison.json` |
| `results/predictions.jsonl` | 1581 条：原始模型输出字符串、全图与各 crop 坐标、crop 区域、最终坐标、命中 |
| `results/raw_result_sha256.json` | 26 个原始结果文件的 SHA256（原始文件约 6.9 MB，未随仓库发布） |

## 核验

```bash
cd experiments/colab-sdpa-repro
python analyze.py                 # 预期：single 864、MVP 1025、oracle 1114，mismatches 0
python compare_with_baseline.py   # 预期：colab 1025、repo 1025、per_case_compared 1255
```

两个脚本只用 Python 标准库，只读已提交文件，不加载模型、不访问网络。`export_predictions.py` 需要未发布的原始结果目录和 ScreenSpot-Pro 标注。

## 运行中的问题记录

- `colab exec` 默认 30 s 超时会中断执行；长任务改为在 VM 上 `nohup` 后台运行。
- Colab 共享 IP 访问 Hugging Face 时出现 HTTP 429，图片首次只下载到 497/1581 张；用逐文件直链加退避重试补齐后，确认 1581 张全部存在才启动正式运行。
- 第一次启动全集时脚本仍是冒烟模式，并有残留进程占用 torchrun 端口；已全部终止并确认 VM 上脚本版本后重新启动，正式结果只来自这一次运行。
- 计算消耗约 20.5 Colab compute units（A100 实测 5.30 units/h）。
