# 复现与核验说明

## 固定来源与环境

精确 revision 和源码 SHA256 见 [SOURCE_MANIFEST.json](../SOURCE_MANIFEST.json)。使用 [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b)、[ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/tree/210e78d3844251110bff86c95835ebd37a6930fa) 和开发用 [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c)。

实际已验证环境为 Linux、H100、Python 3.10.21，torch 2.6.0+cu124、torchvision 0.21.0+cu124、transformers 4.57.1、flash-attn 2.8.0.post2、qwen-vl-utils 0.0.11、accelerate 1.7.0、Pillow 9.4.0、numpy 1.24.0。上游 requirements.txt 是保留的原文件，不等于此次环境的最小安装锁定文件；FlashAttention 需要匹配 CUDA/编译环境。

## 原基线入口

模型与图片需另行下载到本机路径。以下从仓库根目录运行，替换三个 `/path/to/...` 路径。先用新的输出目录运行 8 条 smoke，再删除 `--smoke-count 8` 并指定另一个新的输出目录运行完整 1581 条。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 \
  third_party/MVP/repro_tools/run_baseline.py \
  --run-dir ./runs/smoke-example --smoke-count 8 \
  --model_path /path/to/Qwen3-VL-8B-Instruct \
  --json_file_dir /path/to/ScreenSpot-Pro/annotations \
  --base_image_dir /path/to/ScreenSpot-Pro/images \
  --attn_layer 24 --target_token_id ',' --max_inferences 2 --batch_size 1

python third_party/MVP/repro_tools/validate_run.py ./runs/smoke-example --expected-total 8
# 完整运行结束后对其独立目录使用 --expected-total 1581。
```

封装保存完整样本日志、源码/环境哈希和输入顺序，独立评分脚本检查完整、唯一和错误状态。新环境/设备运行可能有数值差异；不能保证恰好复现本次 1025。新增 `repro_tools/` 来自本项目，未修改原 MVP 推理源码。当前发布仓库的 Git commit 会进入新运行的审计记录，与原始上游 commit 分开理解。

## 已完成改动及四卡实验的代码边界

`experiments/` 保存各轮实际执行的源码字节，便于审查方法和追踪 SHA。centroid 复用完整基线候选，无新增模型推理；context、vote-dedup 和 four-gpu 控制器还依赖原实验的 preregistration、输入白名单、划分、source_contract、基线日志等。部分证据未发布，部分代码保留原容器目录。因此这些目录是可审查的执行源码快照，**不是克隆后只改模型/数据路径即可全部重跑的一键包**。本仓库不上传模型权重、图片、完整容器日志或认证配置。

原始证据保存在实验归档中；发布结果包含来源 SHA，但没有原始证据的第三方不能仅凭该哈希独立重算完整历史分数。内部代码追踪有独立 commit/tag 和 bundle；GitHub 发布时间属于事后归档，事前冻结由各轮 freeze/hash 与首次预测时序证明。

## 已完成结果导出检查

```bash
python tools/export_completed_cases.py \
  --evidence-root /path/to/mvp-screenspot-pro \
  --output-root . --verify-only
```

此命令需要完整原始实验归档，核对原标注及预测并验证已提交的 8 个说明/结果文件。缺少证据时会失败，不从当前 GitHub 文件伪造独立核验。CSV/JSON 同时保留正确性变化和仅坐标变化，可直接用于 case 分析。

## 来源与许可

MVP 原 README 声明 Apache-2.0，Qwen 文件保留其原版权头；对应全文附于 [third_party/MVP/LICENSE](../third_party/MVP/LICENSE)，文本取自 [Apache 官方来源](https://www.apache.org/licenses/LICENSE-2.0.txt)。本项目新增内容与第三方来源见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。
