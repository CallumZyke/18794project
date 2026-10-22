# 18794project

MVP + Qwen3-VL-8B-Instruct 的 ScreenSpot-Pro 基线复现、改进实验及逐 case 结果对照。

当前已独立核验的最好 ScreenSpot-Pro 结果为 **1025/1581 = 64.8324%**。这是当前公开代码的复现结果，不能称为精确复现论文中的 65.3%。目前尚未获得已确认的 Pro 提升；已完成的负结果、开发集变化和未完成阶段一并保留。

## 已完成实验

| 方法 | 评测范围 | 原基线 | 改动后 | 改善 / 退步 | 结论 |
|---|---|---:|---:|---:|---|
| 原 MVP | ScreenSpot-Pro 全部 1581 条 | — | 1025/1581，64.8324% | — | 当前最好，已独立核验 |
| centroid-v1 | ScreenSpot-Pro 全部 1581 条 | 1025 | 1021，64.5794% | 2 / 6 | 净退步 4 条 |
| context-v1 | ScreenSpot-v2 独立开发 64 条 | 59 | 59 | 0 / 0 | 开发门槛未通过，未跑 holdout / Pro |
| vote-dedup-v1 | ScreenSpot-v2 独立筛选 128 条 | 123 | 121 | 2 / 4 | 筛选门槛未通过，未跑 253 条确认 / Pro |

另有一次第二环境独立复现（Colab A100、`sdpa`、单卡）：MVP 同为 1025/1581，单视角 864/1581（54.65%），oracle 1114/1581（70.46%）；与已接受 baseline 逐条比较，至少 48 条对错不同、正反抵消。见 [colab-sdpa-repro](experiments/colab-sdpa-repro/README.md)。

不同数据集的分数不可横向混作 ScreenSpot-Pro 报分。详见 [实验说明及变化 case](docs/COMPLETED_EXPERIMENTS.md) 和 [机器可读结果](results/summary.json)。逐 case 文件同时区分正确性变化与仅坐标变化。

## 代码与来源

- `third_party/MVP/`：来自 [ZJUSCL/MVP](https://github.com/ZJUSCL/MVP) 的固定提交源码，保留原署名与文件内容；其中 `repro_tools/` 是本项目新增的日志和审计封装。
- `experiments/`：各实验实际执行的核心源码；源文件 SHA256、模型和数据 revision 见 [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)。
- `results/`：汇总及相对原基线发生变化的 cases。
- `tools/`：导出与检查结果的脚本。

模型始终为同一 Qwen3-VL-8B-Instruct，没有训练或微调。原模型权重、完整数据集图片、容器日志与认证配置不随仓库发布。模型和数据请从上述固定 revision 获取。

## 审计与复现边界

原始 baseline 与各改动保留完整样本分母，结果经独立覆盖、唯一性、预测冻结和标注重算检查。仓库中的方法源码为实际执行版本，部分运行脚本保留原实验容器的 `/tmp/mvp-repro-20261021` 路径；完整重跑还需要未打包的原运行证据和冻结清单；具体边界见复现说明。核心上游推理入口为 `third_party/MVP/mvp_sspro_qwen3vl.py`。

开发集用于形成和筛选假设，独立确认集仅验证选定的单一候选；ScreenSpot-Pro 不用于反复选择方法或参数。四卡实验的 dev192 已完整核验；独立确认阶段因预注册计算预算停止，未评分、未启动 Pro。方法与预注册协议见 [four-gpu-v1](experiments/four-gpu-v1/README.md)。

## 使用与结果核验

评测环境、运行入口和核验命令见 [复现说明](docs/REPRODUCTION.md)。变更案例文件是已完成结果的事后报告，不参与新方法选择。

内部实验版本与发布仓库的对应记录见 [CODE_TRACKING.json](CODE_TRACKING.json)。这些历史 tag 属于独立的证据仓库，不能与本发布仓库的提交混同。

## 四 GPU 固定开发实验

使用同一 8B 模型，比较第二 crop 新增覆盖、较小 crop 上下文、mean-head attention 三个固定变体。dev192 是已见开发数据，独立确认只允许唯一入选方案。

| 方法 | baseline → variant | 变化（百分点） | 改善 / 退步 | 坐标变化 | 实际 generate |
|---|---:|---:|---:|---:|---:|
| baseline | 182/192 → 182/192 | +0.0000 | 0 / 0 | 0 | 731 |
| marginal_coverage | 182/192 → 183/192 | +0.5208 | 1 / 0 | 6 | 731 |
| half_crop | 182/192 → 175/192 | -3.6458 | 1 / 8 | 184 | 768 |
| mean_head | 182/192 → 182/192 | +0.0000 | 1 / 1 | 54 | 731 |

唯一入选方案：`marginal_coverage`。sealed253 未完整完成，不报告部分准确率或确认成功。 **这些都是 ScreenSpot-v2 结果；没有新的 ScreenSpot-Pro 报分。** [方法、分区结果和全部变化 cases](docs/FOUR_GPU_EXPERIMENT.md)。

本轮耗时约 15.4 分钟，累计 3523.33 GPU 秒；四卡 dev 的整卡 SM 利用率采样均值约 45%–50%，四卡均参与但未持续满载。遥测包含其他用户进程，详见 [资源与审计摘要](results/four_gpu_resource_summary.json)。

独立确认还缺 baseline 26 条、候选 35 条，共 61 次样本推理；保持原方法补齐的额外 600 GPU 秒方案正在等待预算确认，没有自行补跑。
