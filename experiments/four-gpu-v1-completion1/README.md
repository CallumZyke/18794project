# 四卡确认集补齐（four-gpu-v1-completion1）

本目录是实际执行的补齐代码，与冻结 SHA 一致。它保留原 marginal_coverage 方法，仅补齐上一轮 61 次缺失推理，445 条缓存逐字节保留。原预算停止记录仍是独立历史。

额外授权上限为 600 GPU 秒，实际 227.0964 GPU 秒；四个进程组的加载、推理和清理均计入。确认集两臂各 253 条完整冻结后，单独 CPU 进程评分。baseline 与候选均 241/253，2 改善、2 退步，p=0.6875，未通过预注册门槛，因此没有运行 Pro。详见 [完整结果和变化案例](../../docs/FOUR_GPU_COMPLETION.md)。

`variants.py` 与父实验字节相同；新增 `infer.py` 只运行固定分片的缺失后缀，`merge.py` 检查并合并旧/新记录，`score_completion.py` 在完整冻结后评分。`controller_core.py` 原样复用父调度器，`controller.py` 施加独立补齐预算。

内部事前版本为 `mvp-four-gpu-completion1-frozen-20261022`，结果归档为 `mvp-four-gpu-completion1-result-20261022`；与公开仓库的 Git 历史映射见 [CODE_TRACKING.json](../../CODE_TRACKING.json)。预注册哈希见本目录 `preregistration.json` 与 [源码清单](../../SOURCE_MANIFEST.json)。

完整运行依赖原容器 `/tmp/mvp-repro-20261021` 路径及未公开打包的完整缓存、选择清单、授权记录、图片和模型；不能仅 clone 后直接重跑控制器。冻结记录列出的未打包输入仍保留哈希，以便区分实际代码和证据完整性。不会把事后合并冻结当作旧预测的事前证明。
