# 6-Minute Classroom Live Demo & Presentation Script

- **Event:** CMU 18-794 Final Project Live Demo & Presentation
- **Date & Venue:** Friday, December 4, 2026 · 13:00–15:50 · Porter Hall (PH) 100
- **Format:** `1 min Overview + 4 min REAL-TIME Live Demo + 1 min Q&A` (Total: `6:00 / 360s`; pre-recorded video is NOT accepted during the live slot)
- **Live App & CLI Launch:** `VSR · GUI Grounding Lab` (`python demo/app.py --preload --share` in `projects/vsr/`, running on Colab NVIDIA L4 [24 GB] — or A100/H100 for live class — with `--preload` co-residency of `Qwen/Qwen3-VL-8B-Instruct` + auto-mounted `artifacts/checkpoints/gui_actor_native_crop500_seed42` on `microsoft/GUI-Actor-Verifier-2B`, `tau_exit = 0.77`, `tau_mid = 0.57`, `tau_recover = 0.70`, `T* = 1.3920`)

---

## Timeline Summary (`360s` Total)

| Window | Duration | Segment | Core Visual / Action |
|---|---|---|---|
| `0:00–0:20` | 20s | Hook & Problem | Slide 1: ScreenSpot-Pro failure decomposition (`54.65%` / `64.83%` / `70.46%`) |
| `0:20–1:00` | 40s | Method Overview | Slide 2: `vsr_architecture.pdf` (`MVP-Merged`, 2B Critic, `Skip/Verify/Recover` + `2×` Progressive Exit) |
| `1:00–1:15` | 15s | Live Lab Setup | Switch to live Gradio UI (`--preload`), confirm co-resident `8B + 2B LoRA` status bar |
| `1:15–2:15` | 60s | Case 1: `Skip` | `Case 1: PyCharm 5K (Skip)` (`pycharm_macos_20`) -> `1× 8B + 1× 2B`, green `Skip` |
| `2:15–3:20` | 65s | Case 2: `Verify` & `2×` Toggle | `Case 2: Word macOS (Verify)` (`word_macos_57`) -> `3×` `Verify`, then live toggle `Progressive Exit` (`tau_mid=0.57`) -> `2×` exit at `(1200, 205)` |
| `3:20–4:15` | 55s | Case 3: Gate-2 Abstention | `Case 3: Blender (Recover / Verify-Skip)` (`blender_windows_24`) -> `Verify-Skip (Gate-2 disabled)` |
| `4:15–5:00` | 45s | Audience Ad-Hoc Test | Live prompt or screenshot from instructor/TA -> end-to-end execution |
| `5:00–6:00` | 60s | Takeaways & Q&A | Unseen 10-group blind eval parity (`61.86 ± 0.11%` vs. `61.15%` MVP, `p=0.63–0.76`) at `2.48×` 8B (`-38.1%` calls, `-37.0%` est. latency), fair controls, live Q&A |

---

## Segment-by-Segment Script

### `[0:00–0:20]` (20s) — Hook & Problem Statement
- **Slide:** Title + ScreenSpot-Pro (`n = 1,581`) breakdown chart.
- **Spoken Script:**
  > "When GUI agents click tiny icons on 4K displays, single-pass `Qwen3-VL-8B` gets only **54.65%** on ScreenSpot-Pro. Multi-View Prediction—**MVP**—adds two crops and jumps to **64.83%** (paper reports 65.3%), but its public code runs **4× 8B passes on every query** (including a redundant second full-image pass to grab Layer-24 attention) and still leaves a **5.63 pp oracle gap** (`70.46%`) because blind `14 px` clustering breaks 43 easy predictions and mis-selects 46 others."

### `[0:20–1:00]` (40s) — Method (`figures/vsr_architecture.pdf`)
- **Slide:** Dual-panel vector architecture diagram (`vsr_architecture.pdf`).
- **Spoken Script:**
  > "Our system, **Verify–Skip–Recover (VSR)**, keeps the 8B grounder completely frozen and tackles compute overhead in two active stages. First, **`MVP-Merged`** folds attention capture into Call #1 via the Layer-24 `,` token hook—cutting 4 passes to 3 (`16.16 s → 11.72 s` on L4, verified bit-exact on 36 same-GPU Dev samples). Second, we adapt **`GUI-Actor-Verifier-2B`** on Fold 0 with LoRA (`500×500` hollow-red-circle local crop), calibrate it on Fold 1 (`AUROC 0.8588`, `T* = 1.3920`), and route queries dynamically: **Skip** at `1× 8B` when `s_0 >= 0.77`, **Verify** across attention crops (with an optional VSR 1.5 **Progressive Exit** at `2× 8B` when Crop #1 already clears `tau_mid = 0.57`), and prune noisy 4th-crop recovery after it rescued only 4.0% on Dev Type C."

---

### `[1:00–5:00]` (240s) — REAL-TIME Live Demo (`VSR · GUI Grounding Lab`)

#### `[1:00–1:15]` (15s) — Pre-Warmed Live System Check (`--preload`)
- **Action:** Switch browser tab to the live Gradio URL launched with `python demo/app.py --preload --share`. Point to the top **Engine Ready (Preloaded)** status bar confirming co-resident `Qwen/Qwen3-VL-8B-Instruct` + `microsoft/GUI-Actor-Verifier-2B` (`gui_actor_native_crop500_seed42`), OOM caps (`8B max_pixels = 8,847,360`, `2B max_pixels = 2,116,800`), and default sliders (`tau_exit = 0.77`, `tau_mid = 0.57`, `tau_recover = 0.70`, `Temperature T* = 1.3920` at `0.0001` precision).
- **Spoken Script:**
  > "Switching now to our live Gradio workbench on Colab GPU—launched with `--preload` so both the 8B grounder and seed-42 LoRA 2B Critic sit co-resident and warmed up in a single shared GPU cache with strict `max_pixels` bounds; everything you are about to see runs live."

#### `[1:15–2:15]` (60s) — Case 1: `Skip` Early Exit (Protect Easy Targets, Save Compute)
- **Action:** Click **`Case 1: PyCharm 5K (Skip)`** (`pycharm_macos_20`, Fold 1 `both_correct`, `5120×2880` 5K screenshot clamped automatically to `<= 8,847,360` pixels, instruction `"run current code"`). Click **Run VSR**.
- **Expected Live Telemetry:**
  - Decision badge: **`Decision Branch: Skip` (Green)**; Calls: **`1x 8B + 1x 2B`**; live `Total` + `Refinement: +... ms` (`L_total - L_base`) readout (`~4.4 s` mean on the 3×30 L4 timing benchmark—`4.27 s` 8B full + `0.15 s` 2B `crop500`, `~6.7 s` on 5K clamped inputs—vs. `11.72 s` for 3-pass `MVP-Merged` and `16.16 s` for 4-pass Legacy MVP).
  - Calibrated score `s_0 >= tau_exit` (`0.77` at `T* = 1.3920`) next to the `500×500` hollow-red-circle critic crop (`gui_actor_native_crop500`) at `p_0` inside the green Run play button.
- **Spoken Script:**
  > "First, `pycharm_macos_20`—a 5K PyCharm toolbar icon automatically clamped inside our 4K pixel budget. `MVP-Merged` runs a single full-image pass, extracts `p_0` plus the Layer-24 `,` attention map, and scores the `500×500` hollow-red-circle crop with our 2B LoRA Critic in `~0.15` seconds. Because `s_0` clears `tau_exit = 0.77`, VSR takes the **green Skip branch** (`1× 8B + 1× 2B`), eliminating nearly all multi-crop refinement overhead."

#### `[2:15–3:20]` (65s) — Case 2: `Verify` Rescue & Live `2×` `Progressive Exit` Toggle
- **Action:** Click **`Case 2: Word macOS (Verify)`** (`word_macos_57`, Fold 0 `rescued_by_mvp`, `2560×1440`, instruction `"show/hide formatting marks in word"`). First click **Run VSR** with default settings (`Enable Progressive Exit` unchecked); then check **`Enable Progressive Exit (Allow 2x early exit after Crop #1)`** (`tau_mid = 0.57`) and click **Run VSR** again.
- **Expected Live Telemetry:**
  - **Default Frozen VSR (`Enable Progressive Exit = False`):** Full-image `p_0 = (704, 144)` misses the formatting-marks icon (`s_0 < 0.77`), triggering two `1288×728` (`2×` upsampled) attention crops; Critic (`T* = 1.3920`) selects `p_1 = (1200, 205)` inside GT bbox `[1190, 192, 1220, 221]` -> **`Decision Branch: Verify` (Amber)**, **`3x 8B + 3x 2B`**.
  - **Live VSR 1.5 Toggle (`Enable Progressive Exit = True`, `tau_mid = 0.57`):** Crop #1 `p_1 = (1200, 205)` immediately clears `tau_mid = 0.57`, so VSR halts before running Crop #2 -> **`Decision Branch: Progressive-Verify (2x Exit)` (Teal)**, **`2x 8B + 2x 2B`**, returning the exact same rescued point **`(1200, 205)`** while cutting refinement crop cost in half.
- **Spoken Script:**
  > "Next, `word_macos_57`—the tiny formatting-marks icon in Word where the full-image pass misses at `(704, 144)` and scores below `0.77`. Under our frozen `3×` policy, VSR runs both attention crops and our calibrated LoRA Critic selects the rescued toolbar coordinate `(1200, 205)`—the same mechanism that also fixes `13/18` Type A over-refinements on unseen apps. Now watch the **Progressive Exit** toggle (`tau_mid = 0.57`, tuned strictly on Fold 1): because Crop #1 already lands squarely on the icon with high confidence, VSR exits early at **`2× 8B`** with the exact same `(1200, 205)` click, skipping Crop #2 completely."

#### `[3:20–4:15]` (55s) — Case 3: Gate-2 `FALLBACK_VERIFY_SKIP` (Graceful Abstention)
- **Action:** Click **`Case 3: Blender (Recover / Verify-Skip)`** (`blender_windows_24`, Fold 0 `both_wrong` / `Type C`, `2560×1440`, instruction `"Add a Set Position Node"`). Leave `Enable Gate-2 Recover` unchecked (default) and click **Run VSR**.
- **Verified Gate-2 Production Branch (`FALLBACK_VERIFY_SKIP` — Graceful `Verify-Skip` Abstention):**
  - *Live Visuals:* All three candidates `{p_0, p_1, p_2}` score below `tau_recover = 0.70` -> Gate-2 guard renders **`Decision Branch: Verify-Skip (Gate-2 disabled)`** (Slate badge, **`3x 8B + 3x 2B`**, `tau_gate2=0.70, delta_rec=0.05 (Gate-2 disabled)`) without wasting a 4th 8B call (while the `Enable Gate-2 Recover` checkbox remains available during Q&A to inspect side-by-side raw `A(u)` vs. Gaussian soft-suppressed `A'(u)` heatmaps).
  - *Spoken Script:* "Finally, `blender_windows_24`—a hard `Type C` node-editor query where all three candidates score below `0.70`. Rather than blindly burning a fourth 8B call, our pre-registered Gate-2 study on all 300 Dev Type C samples showed that Gaussian soft suppression rescued only `12/300` (`4.0%`, vs. `13/300` unmodified third crop) and suffered `-11` regressions on 47 low-confidence non-Type-C queries (`-0.66%` net Dev accuracy). So Gate 2 cleanly disables Recovery (`Verify-Skip (Gate-2 disabled)`), turning calibrated low scores into **principled abstention** before execution."

#### `[4:15–5:00]` (45s) — Audience Ad-Hoc Upload / Custom Prompt
- **Action:** Invite the instructor or TA to suggest a target element on the current Dev screenshot OR upload/paste an unseen screenshot + natural-language instruction into the Gradio upload box and click **Run VSR**.
- **Spoken Script:**
  > "Before we wrap up, we'd love an ad-hoc prompt from the room—feel free to name any element on screen or give us a fresh screenshot and instruction, and we'll watch the live call counter, refinement overhead, attention map, and calibrated critic scores respond in real time."
- *(Point directly to the returned pixel marker, branch badge, 8B/2B call counts, and wall-clock / refinement latency.)*

---

### `[5:00–6:00]` (60s) — Takeaways & Q&A
- **Slide:** Summary card (Sealed Holdout 3-seed parity + savings breakdown + fair B2/B3/B4 controls).
- **Spoken Script:**
  > "To summarize: in our **single-shot blind evaluation across 10 unseen app/platform groups (`n = 520`, 3 critic seeds, frozen Fold-1 threshold `tau_exit = 0.77`, offline replay over cached candidates)**, VSR `Verify+Skip` **matches multi-view accuracy** (**`61.86 ± 0.11%`** vs. `61.15%`, Exact McNemar `p = 0.63–0.76`, 10-group CI `[-1.9%, +3.8%]`) while cutting 8B calls by **38.1%** (`4.00 → 2.48×` vs. Legacy MVP, and `3.00 → 2.48×` over 3-pass `MVP-Merged`) and estimated L4 latency from `16.16 s` (`11.72 s` `MVP-Merged`) down to **`10.18 s`**—with post-hoc Fold-1 tuned `Progressive Exit` (`tau_mid = 0.57`) pushing calls down further via `2×` intermediate exits. Compared to fair controls, LoRA nearly doubles safe `1×` early-exit coverage over calibrated zero-shot `B3` (`14.0% → 26.2%`) and beats 8B's own logprob by `+4.2 pp` precision at matched `26.2%` coverage (`91.0%` vs. `86.8%`)—while honestly showing that heuristic agreement (`B2`, `61.15%` at `2.54×`) is a strong `2×/3×` baseline whenever true `1×` early exit or calibrated abstention isn't needed. Thank you—we're happy to take questions."

---

## Pre-Demo Verification & Contingency Checklist (Dec 4, 12:45 PM)
1. **Colab GPU `--preload` Warm-Up (`T - 15 min`):** Launch `python demo/app.py --preload --share` on Colab L4/A100/H100, confirm the Gradio banner reads **`Engine Ready (Preloaded)`** with `gui_actor_native_crop500_seed42` mounted (`tau_exit = 0.77`, `tau_mid = 0.57`, `T* = 1.3920`), and click **Case 1** once so Gradio image/websocket serialization is hot before `1:00 PM`.
2. **Backup Instance:** Keep a second pre-authenticated Colab/Gradio endpoint ready in a pinned browser tab (and confirm `colab status` after class so `colab stop` is run promptly).
3. **Network Drop Contingency:** If PH 100 Wi-Fi drops mid-demo, switch immediately to tethered mobile hotspot (pre-paired on laptop) to preserve real-time remote inference; keep local screenshot inputs ready for instant upload.
4. **Final Metrics Synced:** Both Phase-1 Dev (`n = 1,061`) and Phase-2 Single-Shot Sealed Holdout (`n = 520`, 3 seeds) numbers, figures, and L4 timing benchmarks are fully synced across `report/main.pdf`, `demo/app.py`, and this script.
