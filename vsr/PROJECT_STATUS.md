# PROJECT_STATUS — Verify–Skip–Recover (CMU 18-794)

> 创建日期：2026-11-27 ｜ 最后更新：2026-11-27 ｜ 版本：2.0  
> 阶段：**Phase 2 COMPLETE（3-Seed 终训 + 唯一一次 520 题密封盲测 + 8 页论文与讲稿回填全部完工）**

---

## 1. 硬性防泄露边界（Strict Anti-Leakage Boundary）

| 划分 | 题数 | 应用组数 | 用途与权限 | 状态 |
|---|---:|---:|---|---|
| **Dev Pool (`Fold 0 + Fold 1`)** | **1,061** | **16** | 训练、消融、阈值选择、Temperature Scaling 校准 | **ACTIVE** |
| — `Fold 0` | 555 | 8 | Hard-Negative LoRA 训练集（`vivado_windows`, `blender_windows`, `unreal_engine_windows`, `illustrator_windows`, `android_studio_macos`, `windows_common_windows`, `word_macos`, `matlab_macos`） | ACTIVE |
| — `Fold 1` | 506 | 8 | 跨应用独立验证集 & Temperature Scaling 校准（`solidworks_windows`, `fruitloops_windows`, `davinci_macos`, `pycharm_macos`, `vmware_macos`, `macos_common_macos`, `powerpoint_windows`, `origin_windows`） | ACTIVE |
| **Sealed Holdout (`Fold 2`)** | **520** | **10** | **Phase 1 全程封存；Phase 2 仅用固化 Dev 阈值执行唯一一次盲测**（`inventor_windows`, `autocad_windows`, `premiere_windows`, `photoshop_windows`, `vscode_macos`, `quartus_windows`, `linux_common_linux`, `excel_macos`, `eviews_windows`, `stata_windows`） | **EVALUATED ONCE (DONE)** |

- 只读基线资产（严禁修改）：`d:\Andrew\Code\CMU\18794\projects\midterm_baseline\`、`d:\Andrew\Code\CMU\18794\18794project\`。
- 严禁对任何课程仓库执行 `git push`；严禁动用 GCP / Vertex AI（`focus-champion-509520-p1`）。

---

## 2. 已核实基线基准（Verified ScreenSpot-Pro Denominators）

来源：`projects/vsr/data/build_manifest.py` 对 26 份 SDPA MVP 结果与标注 JSON 全量复算（`artifacts/manifest_audit.json`）。

| 指标 | 数量 / 总数 | 比例 | 备注 |
|---|---:|---:|---|
| Total Samples (`ScreenSpot-Pro`) | 1,581 / 1,581 | 100.00% | 26 个 app_group，唯一 `id=1581`，唯一 `img_filename=1581`（1 个跨应用 basename 碰撞已记录） |
| `B0` Single Pass (`full_ok`) | 864 / 1,581 | 54.65% | 全图首轮预测命中率 |
| `B1` MVP (`final_ok`) | 1,025 / 1,581 | 64.83% | 2 crops + 聚类投票最终命中率 |
| `Oracle@raw` (`any_ok`) | 1,114 / 1,581 | 70.46% | 3 个原始候选中至少 1 个命中 |
| `Augmented Oracle` (含浮点聚类质心) | 1,114 / 1,581 | 70.46% | 浮点质心未引入额外 Oracle 增量；`centroid != final` 共 7 例 |
| `P(MVP correct ∧ all raw candidates wrong)` | 0 / 1,581 | 0.00% | 验证通过（MVP 不会凭空创造正确点） |
| `both_correct` | 821 / 1,581 | 51.93% | 全图与 MVP 均对 |
| `rescued_by_mvp` | 204 / 1,581 | 12.90% | 全图错、MVP 救回 |
| `broken_by_mvp` (Type A) | 43 / 1,581 | 2.72% | 全图对、MVP 改错 |
| `selection_miss` (Type B) | 46 / 1,581 | 2.91% | 原始候选中有对的但聚类投票选错 |
| `both_wrong` (Type C) | 467 / 1,581 | 29.54% | 3 个原始候选全错 |
| — Type C `center_in_crop` 覆盖 / 漏检 | 256 / 211 | 54.82% / 45.18% | `bbox_intersect=261`, `full_contain=250` |

已知数据边界（已在 `build_manifest.py` 中处理）：
1. `largest_group != groups[0]` 共 232 例（MVP 按 `size + avg_coverage / 1000` 选最优组）。
2. `excel_macos_63` 质心在半像素边界 `(469.5, 178.0)` vs `x1=470`，严格按未四舍五入浮点判定 `in_bbox=False`。
3. `inventor_windows_60` 官方标注 `target_bbox = [135, -1, 151, 19]` 含负 `y1`，校验使用 `x1 < x2 and y1 < y2`。
4. `results/Qwen3-VL-8B-Instruct_k2_sdpa/` 含非 JSON 文件 `timing.csv`，按 `configs/splits.json` 显式 26 组加载。
5. `blender_windows_26` 与 `excel_macos_33` 共享 basename `screenshot_2024-12-02_13-27-03.png`，唯一键必须使用完整 `img_filename`。

---

## 3. 运行环境与存储同步路径

- **本地开发机（Windows CPU）**：Python `3.13.16`（纯 CPU 模块导入仅依赖 stdlib + NumPy；`src/mvp_engine.py` 延迟加载 `torch` / `transformers`）。
- **Colab GPU 目标环境**：`google-colab-cli v0.7.5`，`transformers==4.57.1` + `sdpa` + `peft` + `qwen-vl-utils`。
- **Google Drive 持久目录**：`/content/drive/MyDrive/18794_vsr/`（并同步回本地 `d:\Andrew\Code\CMU\18794\projects\vsr\artifacts\`；每次 GPU 任务结束后强制执行 `colab stop`）。

---

## 4. 门禁追踪（Gate Tracker）

| Gate | 决策问题 | 状态 | 依据产物 |
|---|---|---|---|
| **Gate 1** | Critic 底座（`GUI-Actor-Verifier-2B` vs `Qwen3-VL-2B`）与输入形式（`native` vs `dual_view_crosshair` vs `no_mark_centered`）推荐 | `DECIDED (gui_actor_native_crop500, T*=1.3920)` | `Fold 1` (`n=506`): AUROC `0.8588`, AUPRC `0.9047`, ECE `0.0779`, Raw3 `63.24%`（胜出 `dual_view` `0.8428` / `no_mark` `0.8384` / `Qwen3-VL-2B` `0.8309`） |
| **Gate 2** | Recovery 分支保留 vs 止损（优雅降级为 `Verify–Skip`） | `DECIDED (FALLBACK_VERIFY_SKIP)` | Dev Type C (`n=300`): `unmodified_third` `13/300` (`4.33%`) vs `gaussian_soft_suppression` `12/300` (`4.00%`, 净变化 `-0.66%`, 非 Type C 低置信改错 `-11`) |
| **Gate 3** | Phase 2 放行：3-Seed 终训与唯一一次盲测（Andrew 拍板放行） | `APPROVED & COMPLETED` | `artifacts/phase2_holdout/holdout_evaluation_summary.json` |

---

## 5. Workstream A–D 模块状态

| Workstream | Milestone | 模块 / 文件 | 状态 |
|---|---|---|---|
| **A (数据与基础设施)** | M1 | `configs/splits.json` | `DONE` |
| **A (数据与基础设施)** | M1 | `data/build_manifest.py` -> `artifacts/all_candidates.jsonl`, `artifacts/manifest_audit.json` | `DONE` |
| **A (数据与基础设施)** | M1 | `src/__init__.py`, `src/mvp_engine.py` (`MVP-Merged` + Suppression/IoU) | `DONE` |
| **A (数据与基础设施)** | M1 | `tests/test_manifest_and_splits.py`, `tests/test_suppression_and_iou.py` | `DONE` |
| **D1 (8 页论文框架)** | M2 | `report/` (`style.sty`, `main.tex`, `main.pdf`, `figures/`, `references.bib`, `presentation_6min.md`) | `DONE` |
| **D2 (实时 Demo)** | M3 | `demo/app.py`, `tests/test_demo_smoke.py` (`10/10` smoke) | `DONE` |
| **B1 (Colab 实测 & B3/B4)** | M4 | `scripts/colab_driver.py`, `src/critic.py`, `1581/1581` 图像核验、`36/36` 等价性 (`0.0` 差)、`1061` `B3`/`B4` 缓存 | `DONE` |
| **B2 (Gate 2 & LoRA)** | M5 | `src/train_critic.py`, Gate 2 `FALLBACK_VERIFY_SKIP`, `seed=42` LoRA + `Fold 1` 校准 | `DONE` |
| **C (离线回放与晨间报告)** | M6 | `src/vsr_policy.py`, `src/evaluate.py`, `tests/test_vsr_policy_offline.py`, `artifacts/figures/`, `artifacts/morning_gate_report.md` | `DONE` |

---

## 6. 第一阶段 Dev 实测与统计摘要（NVIDIA L4, `n=1,061` Dev / `n=506` Fold 1）

- **`MVP-Merged` 等价性与硬件实测**：`n=36` Dev 样本上 `100.0%` (`36/36`) 首轮坐标与原始输出一致，Layer-24 注意力最大绝对差 `0.0`，两个 crop 框最小 `IoU = 1.0`。NVIDIA L4 共存峰值显存 `17,888.01 MB`（8B 峰值 `17,892.86 MB`，LoRA 训练 `5,612.39 MB`）；`n=1,061` 全图 `8B` 均值 `5,932.5 ms`（`n=36` 基准 `6,587.5 ms`），`8B Crop` 均值 `3,647.3 ms`，`2B crop500` 均值 `115.7 ms`。`B4` 缓存重跑 `full_point_rerun` 命中 `611/1,061` (`57.59%`)，基线分母仍锚定官方 `608/1,061` (`57.30%`)。
- **核心策略指标（`tau_exit=0.77`, `T*=1.3920`）**：
  - **`VSR Verify` (`C_raw`)**：`Fold 1` `63.24%` (`320/506`)，全 Dev `67.39%` (`715/1,061`, `3.00× 8B`, Exact McNemar `p=7.34e-23` vs `B0`)。
  - **`VSR Verify+Skip` (Gate-2 生效构型)**：`Fold 1` `63.04%` (`319/506`, Skip `28.46%`, 早停精度 `95.14%`, 误杀 `1/56=1.79%`, `2.43× 8B`)；全 Dev `67.20%` (`713/1,061`, Skip `33.74%`, 早停精度 `96.37%`, `124` 救回样本误杀 `4/124=3.23%`, `2.33× 8B`, L4 模拟 Mean/Median/P95 `11.03s / 11.00s / 16.97s`, Exact McNemar `p=2.39e-22` vs `B0`, App-Clustered 95% CI `[+7.4%, +12.5%]`)。
  - **对比基线 (`Dev n=1,061`)**：`B0` `57.30%` (`608`)、`B1 MVP` `66.64%` (`707`, `4.00× 8B`, `16.87s`)、`MVP-Merged` `66.64%` (`707`, `3.00× 8B`, `13.23s`)、`B3 Native 2B` `65.69%` (`697`)、`B4 Mean Logprob (95%P)` `66.64%` (`707`, Skip 仅 `6.88%`, `2.86× 8B`)。

---

## 7. 第二阶段 Sealed Holdout 最终盲测摘要（`Fold 2`, `n=520`, 10 款未见软件, 3-Seed `42 / 1024 / 2026`）

> 严格零调参：直接沿用 Phase 1 在 Fold 1 上锁定的 `tau_exit = 0.77`、`B4 mean_logprob = -0.167` 与各随机种子在 Fold 1 拟合的 `T*`（`1.392 / 1.552 / 1.385`，均值 `1.443 ± 0.095`），仅在 Fold 2 执行唯一一次盲测。所有 Phase 2 产物独立存放于 `artifacts/phase2_holdout/`，不污染 Phase 1 Dev 产物。

- **Fold 1 三种子校准稳定性（`n=506`, 1,802 候选）**：AUROC `0.8576 ± 0.0012`，AUPRC `0.9034 ± 0.0012`，Post-Cal ECE `0.0825 ± 0.0061`，Brier `0.1601 ± 0.0024`，Raw3 Val Acc `62.91% ± 0.30%`。
- **同硬件 3×30 延迟测速（NVIDIA L4）**：`8B Full` `4.272 ± 0.002s`（中位 `3.62s` / P95 `7.85s`），`8B Crop` `3.640 ± 0.003s`（P95 `3.69s`），`2B Crop500 Single` `154.6 ± 1.2ms`（P95 `162.7ms`）；Peak VRAM `8B = 19.19 GB` / `2B = 4.41 GB`。
- **Fold 2 误差分解与全量对账（`n=520`, 10 apps）**：`B0 = 256 (49.23%)`，`B1 MVP = 318 (61.15%)`，`Oracle@raw = 353 (67.88%)`；`both_correct = 238`，`rescued_by_mvp = 80`，`Type A = 18`，`Type B = 17`，`Type C = 167`（与 Dev `1,061` 相加严格等于全量 `1,581` 基准）。
- **核心盲测成绩（3-Seed Mean ± Std）**：
  - **`VSR Verify` (`3.00× 8B + 2.88× 2B`)**：**`62.31% ± 0.19%`**（`324.0 ± 1.0 / 520`；三组种子 `62.50% / 62.31% / 62.12%` 全部超过 `B1 MVP 61.15%` 与零样本 `B3 61.35%`），修复 **`13/18` (`72.2%`)** Type A 错杀，Fold 2 校准 ECE 从 `B3` 的 `0.2166` 骤降至 **`0.0686 ± 0.0026`**（降幅 `68.3%`，AUROC `0.8305 ± 0.0024`）。
  - **`VSR Verify+Skip` (Gate-2 生效构型，冻结 `tau_exit=0.77`)**：**`61.86% ± 0.11%`**（`321.7 ± 0.6 / 520`；三组种子 `61.92% / 61.92% / 61.73%` 全部高于 `B1 61.15%` 与 `B4 60.96%`），8B 调用降至 **`2.48 ± 0.02×`**（较原版 MVP `-38.0%`，较 `MVP-Merged` `-17.3%`），实测 L4 延迟降至 **`10.18 ± 0.06s`**（较原版 MVP `16.16s` 提速 **`37.0%`**），Skip 覆盖 **`26.15% ± 0.77%`**（为 `B4` `5.77%` 的 `4.5×`），早停精度 **`90.95% ± 0.86%`**，MVP 救回样本误杀仅 **`5.83% ± 0.72%`**（`4–5/80`）；Exact McNemar vs `B0` `p = 1.85e-15`，10 簇 Bootstrap 95% CI `[+8.3%, +16.6%]`（vs `B1` 均值 `+0.71 pp`，`p = 0.63–0.76`，CI `[-1.9%, +3.8%]`）。
  - **关键对比实证**：未校准零样本 `B3` 在相同 `tau_exit=0.77` 下早停精度暴跌至 `68.81%`，误杀 `42.5%` (`34/80`) 的 MVP 救回样本，整体盲测准确率崩塌至 **`57.69%`**（较 `B1` 显著倒退 `-3.46 pp`, `p = 0.0247`）；证明 Hard-Negative LoRA 与 Temperature Scaling 缺一不可。
- **Colab 资源收尾**：全部 Phase 2 仅消耗 **`5.80`** 算力点（余额 `2,711.99` 点），`colab status` 已核验 `No active sessions.`。
