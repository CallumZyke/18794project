# four-gpu-v1

2026-10-22 启动，当前状态为 `budget_exhausted`。dev192 全部完成并独立核验：baseline182、marginal_coverage183、half_crop175、mean_head182。唯一候选 marginal_coverage 的确认评测未跑完，因此不报部分准确率，也未运行 Pro。实际代码保持启动前冻结版本。完整结果和变化 cases 见 [实验报告](../../docs/FOUR_GPU_EXPERIMENT.md)。

| GPU | 方法 | 唯一改动 |
|---|---|---|
| 0 | baseline | 原 MVP |
| 1 | marginal_coverage | 第二 crop 优先覆盖第一 crop 未覆盖的高注意力位置，最终投票仍用原总 coverage |
| 2 | half_crop | crop 从 1288×728 改为 644×364，保持 2 倍 resize |
| 3 | mean_head | 注意力头聚合从 max 改为 mean |

[协议](protocol.json)固定了 192 条已见开发数据、最多一个候选进入 253 条确认数据、显著性与计算预算门槛。控制器不会自行启动 ScreenSpot-Pro；通过确认门槛后仍须审阅并冻结实际 Pro 执行代码。

[预注册](preregistration.json)原文件 SHA256 为 `fa93ddfc7224c80ebdc4e261e6a2d1d1733dbd4e91429affca582b5e8778e703`；内部事前代码追踪提交为 `7ae96e09688cff239cad7db8e35c4c57750ad261`，tag 为 `mvp-four-gpu-v1-frozen-20261022`。此处 GitHub 首次发布是后续归档，不能把发布日期当成推理前冻结时间。

代码保持实际执行字节，不为发布修改算法。原容器输入白名单、完整划分清单及日志未随此目录打包；控制器依赖这些冻结证据和模型/数据目录，因此克隆后不能直接启动相同任务。`variants.py`、`variant_diff.patch` 可独立查看改动，`test_variants.py` 使用合成样例验证规则。
