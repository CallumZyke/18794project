# 18-794 期末项目交接说明

日期：2026-11-27
论文题目：*Verify-Skip-Recover: Critic-Controlled Adaptive Visual Computation for Frozen GUI Grounding Models*
成员：Ke (Callum) Zhao、Xuecheng Liu、Shiyuan (Andrew) Wang、Junbo Huang

## 目前进度

实验和代码都已经跑完了，所有实验结果、原始日志和图表都放进了 Overleaf 的 `Final Report/data/` 里，本地也打了一份完整的交接压缩包（`VSR_Teammate_Handoff_Bundle_20261127.zip`，约 4.9 MB）。

ScreenSpot-Pro 一共 1,581 题，按应用和操作系统分成 26 个互不重叠的组来做三折划分：
- `Fold 0`（555 题，8 组）：只用来训 2B critic 的 LoRA，共 1,238 条正负均衡样本（619 正、619 负）。
- `Fold 1`（506 题，8 组）：用来选视觉 prompt、拟合温度校准参数 `T*` 和选早停阈值（`tau_exit=0.77`，`B4=-0.167`）。
- `Fold 2`（520 题，10 个未见组）：盲测集，直接用 Fold 1 冻住的参数评估一次。论文 Section 4 里单独列出来的几组事后诊断对照也都有明确标注。

## 实验结果（盲测 Fold 2，520 题）

准确率是对期中在 A100（SDPA）上缓存好的候选点池做离线回放，再叠加上 NVIDIA L4 新算的 2B critic 或 B4 置信度分数。延迟由每题实测的 L4 全图耗时和 3x30 次重复测速均值公式估算出来，这套口径在论文 Section 4 里已经说明。

| 方法 | 盲测准确率 (%) | 8B 调用 | 2B 调用 | 首轮 1x 跳过 | 早停精度 | 估算 L4 延迟 | 对 B1 的 McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` 单次全图 | 49.23 (256/520) | 1.00 | 0 | - | - | 4.44s | 1.7e-10 |
| `B1` 原版 MVP (`K=2`) | 61.15 (318/520) | 4.00 | 0 | 0% | - | 16.16s | 基准 |
| `MVP-Merged`（复用 B1 准确率） | 61.15 (318/520) | 3.00 | 0 | 0% | - | 11.72s | - |
| `B2` 一致性规则（14px，零训练） | 61.15 (318/520) | 2.54 | 0 | 0%（46.2% 在 2x 停） | - | 10.04s | 1.00 |
| `B4+B2` 极简级联（无 2B、零训练） | 60.96 (317/520) | 2.47 | 0 | 5.8%（+41.2% 在 2x 停） | 93.3% | 9.80s | 1.00 |
| `B3` 零样本 2B + 校准 (`T*=2.35, tau=0.89`) | 61.35 (319/520) | 2.72 | 2.63 | 14.0% | 91.8% | 11.10s | 1.00 |
| `B4` 8B 自带 Logprob（Fold 1 阈值 `-0.167`） | 60.96 (317/520) | 2.88 | 0 | 5.8% | 93.3% | 11.30s | 1.00 |
| `B4` Logprob（事后同覆盖 26.2%，`-0.238`） | 60.19 (313/520) | 2.48 | 0 | 26.2% | 86.8% | 9.81s | 0.33 |
| VSR (`Verify`，3 种子) | 62.31 ± 0.19 | 3.00 | 2.88 | 0% | - | 12.16s | 0.35-0.53 |
| VSR (`Verify+Skip`，3 种子) | 61.86 ± 0.11 | 2.48 | 2.40 | 26.2% | 91.0% | 10.18s | 0.63-0.76 |
| 候选池理论上限 (Oracle) | 67.88 (353/520) | 3.00 | - | - | - | 11.72s | 上限 |

在 520 题未见应用上，VSR (`Verify+Skip`) 的准确率和原版 MVP 差不多（61.86% 对 61.15%，p 在 0.63 到 0.76 之间，10 组 95% 置信区间 `[-1.9, +3.8]`，没有统计显著差距）。主要收益是省计算，8B 调用从 4 次降到 2.48 次（少了 38.1%，其中 2/3 来自把重复的注意力前向合并成一次，从 4 次变 3 次，剩下 1/3 来自早停，从 3 次变 2.48 次），估算 L4 延迟从 16.16s 降到 10.18s（少了 37.0%）。

如果不训练、也不挂 2B 模型，单用极简规则 `B4+B2` 也能做到 60.96% 的准确率和 2.47 次 8B 调用（估算延迟 9.80s）。在同样按 Fold 1 的 95% 精度规则定阈值时，微调并做过温度校准的 2B critic 首轮 1 次前向就能跳过 26.2% 的样本（B4 只有 5.8%，校准后的零样本 B3 是 14.0%），盲测校准误差 ECE 也压得更低（0.069 对比 0.123，降了 44.2%）。另外它修回了 13/18 个 Type A 错题（全图原本答对、MVP 聚类反倒改错的样本）。

还有两个负结果也写进了论文。第一，只在冻结 8B 的 3 个候选点里做重排（`Verify`），准确率提升不显著（62.31% 对 61.15%，+1.16 pp，p 在 0.35 到 0.53 之间），和 MVP 原论文 Table 9 里 4B 选择器的结果一致。第二，我们试过对全错题（Type C）再切第 3 块图（`Recover`，高斯软抑制加 `IoU<=0.6`），在开发集上只捞回 4.0%（12/300，远低于预设的 10% 门槛），还把 11 题改错了，所以直接砍掉了，最终系统只保留 `Verify+Skip`。

## 关于目前这版论文

实验本身做得很扎实，论文里每个数字都是跑出来的真实数据，原始日志都在，都能对上。但目前 Overleaf 里这版论文的文字初稿和几张图都是直接用 AI 生成的，我没花功夫手动重新画图和细抠行文。

接手之后，建议重点把几张图（特别是架构图和曲线图）重新做一下或美化一下，文字也按自己的习惯顺一顺。`main.pdf` 现在能正常编译，没有报错和排版溢出，正文正好 8.0 页（第 1 到 8 页），参考文献 2 页（第 9 到 10 页），改完注意别把正文挤到第 9 页就行。`AI Usage Policy` 那段我已经删掉了，课程大纲和报告模板都没硬性要求，如果咱们组的 TA 单独要写，到时候补一两句就行。

## 12 月 4 日前还要收尾的事

1. 改图和润色论文，确保改完后正文仍不超过 8 页（参考文献不计页数）。
2. 准备 12 月 4 日 13:00 的 6 分钟现场 Live Demo（1 分钟概览，4 分钟实时演示，1 分钟问答）。Prof. Marios 明确不收录屏，必须现场跑，记得早点去课程表格选好 12 月 4 日的时间段。讲稿初稿在 `01_paper_overleaf/presentation_6min.md`，上台前顺手按上面的表格把口径对一遍（讲清楚准确率和 MVP 持平，补上 `B4+B2` 对照和离线回放说明）。Demo 代码在 `03_code_and_demo/demo/app.py`，支持离线回放和实时 GPU 两种模式；跑实时 GPU Demo 需要的 70.5 MB LoRA 权重没放进 Overleaf 和这个压缩包里，需要时直接找我拿。
3. 录一个 10 到 15 分钟的最终汇报视频，在 12 月 4 日 23:59 前把 8 页 PDF 和 MP4 交到 Gradescope（没有 late days）。提交时记得勾选全部四位组员。

## 文件位置

Overleaf 上 `Final Report/` 里有完整论文源码和图表，`Final Report/data/` 里放了实验数据结果。本地完整交接包 `VSR_Teammate_Handoff_Bundle_20261127.zip`（4.9 MB）的目录如下：

- `01_paper_overleaf/`：Overleaf 源文件（`main.tex`、`references.bib`、`style.sty`、`figures/`）、编译好的 `main.pdf`、6 分钟讲稿初稿 `presentation_6min.md`。Overleaf 源码也单独打成了 `VSR_Overleaf_Final_20261127.zip`。
- `02_experiment_data/`：三折划分 `configs/splits.json`、全部 1,581 题候选池 `artifacts/all_candidates.jsonl` 和 `manifest_audit.json`、Phase 1 开发集与 Phase 2 盲测 3 种子 logits、校准 JSON、3x30 测速 JSON、汇总 CSV/JSON 以及图表。为了方便传，压缩包里没放约 420 MB 的全部 LoRA 权重（`.safetensors`）和 9.4 MB 的稠密注意力缓存（`.npz`），权重配置元数据都留着，完整权重在 Google Drive（`/content/drive/MyDrive/18794_vsr/`）和我本机都有备份。
- `03_code_and_demo/`：全部代码，包含 `data/build_manifest.py`、`src/`、`scripts/`（Colab L4 驱动与任务脚本）、`demo/app.py` 和 `tests/`。

## 纯 CPU 本地复现

不需要 GPU。把 `02_experiment_data/configs` 和 `02_experiment_data/artifacts` 复制到 `03_code_and_demo/` 同级根目录后运行：

```bash
# 重算盲测表里的全部指标、McNemar p 值、Bootstrap 95% 置信区间并重画图
python -m src.evaluate_holdout

# 跑评估单测和数据划分检查
python -m pytest tests/test_holdout_eval_unit.py tests/test_phase2_holdout_integrity.py -v
```
