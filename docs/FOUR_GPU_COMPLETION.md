# 四卡实验：同一候选的独立确认补全

这是 `four-gpu-v1` 的有界补全 `four-gpu-v1-completion1`。原运行仍保留为 **budget_exhausted**：在最初 3600 GPU-seconds 预算下，baseline 完成 227/253、`marginal_coverage` 完成 218/253，未生成完整 sealed 冻结或准确率。用户随后明确批准额外 **600 GPU-seconds**，用于完成缺少的 61 条预测；原预算中止没有被覆盖或追溯视为在原预算内完成。

算法、权重、数据划分、候选选择和确认门槛保持不变。开发集四组已经固定选择唯一候选 `marginal_coverage`，补全期间没有重新选择候选。原 **445 条预测逐字节复用**，只新增 **61 条后缀预测**；最终两组各 253 条按原顺序完整冻结后才评分。模型仍为 Qwen3-VL-8B-Instruct，没有训练、微调或更换模型。

## 完整确认结果

| 范围 | baseline | marginal_coverage | 净变化 | 改善 / 退步 | 单侧精确配对 p |
|---|---:|---:|---:|---:|---:|
| ScreenSpot-v2 sealed253 | 241/253 (95.2569%) | 241/253 (95.2569%) | +0 (+0.0000 pp) | 2 / 2 | 0.6875 |

共同 full-image control 为 **240/253**，本候选自己的 full-image 输出为 **240/253**；两组 full 点不同的样本数为 **0**。同时满足“candidate 正确、共同 full 错、候选自己的 full 也错”的 crop recovery 为 **5**。

原固定门槛为：candidate 相对共同 baseline 净增大于 0；253 条 sealed 单独计算的单侧精确配对 p≤0.05；candidate 命中数不少于共同 full；上述 crop recovery 至少 1 例。开发集不并入确认 p 值。**门槛通过：false。** 完整 sealed253 未通过原先固定的确认门槛；本次没有运行 Pro，也不据此更换候选或重新选择参数。

这不是 ScreenSpot-Pro 分数。已有独立核验的 Pro 最佳结果仍为 **1025/1581 = 64.8324%**，论文 65.3% 的精确复现问题保持原先说明。

## 全部坐标变化案例

共 **8** 条最终坐标变化：改善 2、退步 2、两者都对但坐标变动 3、两者都错但坐标变动 1。数值坐标直接比较，不先四舍五入。完整改变案例保存于 [JSON](../results/four_gpu_completion_case_changes.json) 与 [CSV](../results/four_gpu_completion_case_changes.csv)；未变化样本的数量和命中情况保留在 [summary](../results/four_gpu_completion_summary.json)。

| case ID | instruction | baseline → candidate | 类别 |
|---|---|---|---|
| v2-690 | check the second image | [297, 1323] → [100, 1335] | regressed |
| v2-211 | check battery usage history | [149, 565] → [162, 564] | changed_both_correct |
| v2-406 | star the chatgpt project | [1910, 535] → [1910, 728] | regressed |
| v2-306 | open vscode | [33, 1403] → [33, 468] | improved |
| v2-151 | check microphone permissions | [425, 226] → [79, 465] | improved |
| v2-355 | click the icon to sort by created date | [2328, 351] → [2335, 351] | changed_both_wrong |
| v2-250 | view the 2023 app store awards | [861, 617] → [860, 597] | changed_both_correct |
| v2-740 | check whatsapp business | [1489, 164] → [1492, 190] | changed_both_correct |

## 预算、冻结与核验范围

- 原运行记录 GPU-seconds：3523.326271；本次额外记录 GPU-seconds：227.096419，额外上限为 600。GPU-seconds 是各模型 worker 生命周期之和，不是 GPU 利用率积分。
- 旧中断 worker 已完成记录中的 generate 计数只是下界，因为中断时未落盘的调用可能不在计数内；新增后缀的冻结计数是精确计数。两类计数在 summary 中分别保存，合计仍标为下界。
- 父预注册 SHA256：`fa93ddfc7224c80ebdc4e261e6a2d1d1733dbd4e91429affca582b5e8778e703`。
- 补全预注册 SHA256：`a54c64dd32057f845266abcd67c4d80cca1f245a6e1345501091ec62d9c1bfe3`。
- 原方法 `variants.py` SHA256：`8917ae264dc6f51f5d7e7ef8e96918ecc80bfbceee0ea540f1f9d9daf8546754`；原评分函数 `score.py` SHA256：`eb1c64d4b441124e1a1df0a91a3f3f71971e9c358ccc9aa13ab680e7f1ca7db9`。
- 独立结果审核 SHA256：`a6e23e2a0fd04c9e54876595ad8047137658974776ef9517aa8d2005e71ad69e`。
- 独立执行审核 SHA256：`b995b376123cd27b1223865e48c7e17b6e7191c3808a23d702297e363146e621`，共 271 项检查通过；完整证据文件和发布文件哈希见 [publication manifest](../results/four_gpu_completion_publication_manifest.json)。

独立数值审核与独立执行审核均已通过；审核通过表示完整性、记录一致性及执行边界获得核验，不改变上文算法确认门槛的结果。

独立结果核验器先验证 445 条缓存与父备份逐字节相同、61 条新后缀及两组合并冻结，再从固定版本 ScreenSpot-v2 原始 desktop/web 标注恢复 ID，独立重算完整 253 条的 inclusive bbox 命中、所有配对指标及固定门槛。本导出工具只读取已通过审核的完整结果与保存的标签，不运行模型、重选方法或读取原始 Pro 标注。

记录的源码/模型观察和时间戳不构成持续运行时或 OS 文件访问证明；claim 与不可覆盖的产物也不能证明完全不存在未记录的行为。模型权重张量和全部图像像素没有在本导出步骤重新核验。独立执行审核另行核对进程归属、额外预算及终态无活动实验进程；设备级 telemetry 可能包含其他进程，不等于实验 worker 独占利用率。原预算中止阶段没有计算部分 sealed 准确率，补全结果不应被解释为原先部分结果已经通过确认。

复核导出：

```bash
python tools/export_four_gpu_completion_cases.py --audit <verified-result-audit.json> --execution-audit <verified-execution-audit.json> --backup <completion-backup> --parent-backup <original-backup> --output-dir <staging-dir>
python tools/export_four_gpu_completion_cases.py --audit <verified-result-audit.json> --execution-audit <verified-execution-audit.json> --backup <completion-backup> --parent-backup <original-backup> --output-dir <staging-dir> --verify-only
```
