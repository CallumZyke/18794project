# 18-794 final project handoff

Date: 2026-11-27
Paper: *Verify-Skip-Recover: Critic-Controlled Adaptive Visual Computation for Frozen GUI Grounding Models*
Authors: Ke (Callum) Zhao, Xuecheng Liu, Shiyuan (Andrew) Wang, Junbo Huang

## Current status

All experiments and code are finished. The result files, logs, and plots are in Overleaf under `Final Report/data/`, and there is also a local handoff archive (`VSR_Teammate_Handoff_Bundle_20261127.zip`, about 4.9 MB).

ScreenSpot-Pro has 1,581 queries split by app and OS into 26 non-overlapping groups across three folds:
- `Fold 0` (555 queries, 8 groups): LoRA training for the 2B critic, 1,238 balanced examples (619 positive, 619 negative).
- `Fold 1` (506 queries, 8 groups): prompt selection, temperature scaling (`T*`), and early-exit threshold tuning (`tau_exit=0.77`, `B4=-0.167`).
- `Fold 2` (520 queries, 10 unseen groups): sealed holdout evaluated once with the frozen Fold 1 parameters. Any post-hoc diagnostic checks are marked separately in Section 4 of the paper.

## Holdout results (Fold 2, 520 samples)

Accuracy comes from offline replay over the A100 SDPA candidate pool cached during midterm, combined with new 2B critic and B4 confidence scores run on an NVIDIA L4. Latency is estimated from per-query measured L4 full-image runtime plus the 3x30 timing benchmark averages. Both details are stated in Section 4.

| Method | Holdout Acc (%) | 8B Calls | 2B Calls | 1x Skip | EE Prec | Est. L4 Lat | McNemar p vs B1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` Single-View | 49.23 (256/520) | 1.00 | 0 | - | - | 4.44s | 1.7e-10 |
| `B1` Legacy MVP (`K=2`) | 61.15 (318/520) | 4.00 | 0 | 0% | - | 16.16s | Ref. |
| `MVP-Merged` (copied B1 acc) | 61.15 (318/520) | 3.00 | 0 | 0% | - | 11.72s | - |
| `B2` Agree (14px, no train) | 61.15 (318/520) | 2.54 | 0 | 0% (46.2% @2x) | - | 10.04s | 1.00 |
| `B4+B2` Minimal Cascade (no 2B) | 60.96 (317/520) | 2.47 | 0 | 5.8% (+41.2% @2x) | 93.3% | 9.80s | 1.00 |
| `B3` Calibrated Zero-Shot (`T*=2.35, tau=0.89`) | 61.35 (319/520) | 2.72 | 2.63 | 14.0% | 91.8% | 11.10s | 1.00 |
| `B4` Logprob (Fold-1 thr `-0.167`) | 60.96 (317/520) | 2.88 | 0 | 5.8% | 93.3% | 11.30s | 1.00 |
| `B4` Logprob (Post-hoc Iso-26.2%, `-0.238`) | 60.19 (313/520) | 2.48 | 0 | 26.2% | 86.8% | 9.81s | 0.33 |
| VSR (`Verify`, 3-seed) | 62.31 ± 0.19 | 3.00 | 2.88 | 0% | - | 12.16s | 0.35-0.53 |
| VSR (`Verify+Skip`, 3-seed) | 61.86 ± 0.11 | 2.48 | 2.40 | 26.2% | 91.0% | 10.18s | 0.63-0.76 |
| Raw Candidate Oracle | 67.88 (353/520) | 3.00 | - | - | - | 11.72s | Upper bound |

On the 520 unseen holdout samples, VSR (`Verify+Skip`) lands at roughly the same accuracy as legacy MVP (61.86% vs 61.15%, McNemar p between 0.63 and 0.76, 10-group 95% CI `[-1.9, +3.8]`, no significant difference). The main gain is compute: average 8B calls drop from 4.00 to 2.48 (down 38.1%, with two-thirds coming from merging the duplicate attention pass from 4 to 3 and one-third from early exit from 3 to 2.48), and estimated L4 latency drops from 16.16s to 10.18s (down 37.0%).

A training-free rule cascade (`B4+B2`) with no 2B model already reaches 60.96% accuracy at 2.47 8B calls and 9.80s estimated latency. Under the same Fold 1 95% precision rule, the fine-tuned and calibrated 2B critic gives a much higher first-pass 1x skip rate (26.2%, compared to 5.8% for B4 and 14.0% for calibrated zero-shot B3) and lower holdout calibration error (ECE 0.069 vs 0.123, down 44.2%). It also fixes 13 out of 18 Type A errors where MVP broke a correct full-image prediction.

Two negative results are also in the paper. Reranking the three frozen 8B candidates (`Verify`) does not give a statistically significant gain over MVP (62.31% vs 61.15%, +1.16 pp, p between 0.35 and 0.53), which matches the 4B selector result in MVP Table 9. We also tried adding a third crop (`Recover`, Gaussian soft suppression with `IoU<=0.6`) for all-wrong Type C cases, which only recovered 4.0% on dev (12/300, well below the 10% bar) and broke 11 other queries, so we dropped it and kept `Verify+Skip`.

## Note on the current paper draft

The experiments are solid, and every number in the paper comes from actual runs backed by raw logs you can check directly. But the text draft and figures currently on Overleaf were generated directly with AI, and I did not spend time redrawing the figures or editing the prose by hand.

When you take over, please prioritize redrawing or cleaning up the figures (especially the architecture diagram and curves) and editing the text into your own style. Right now `main.pdf` compiles cleanly with no errors or layout overflows, filling 8.0 pages of main body (pages 1 to 8) plus 2 pages of references (pages 9 to 10), so keep the main body at or under 8 pages when editing. I removed the `AI Usage Policy` section since neither the syllabus nor the template requires it; if our TA asks for one later, we can add a sentence or two.

## Remaining work before Dec 4

1. Redraw or polish the figures and edit the paper text while keeping the main body within 8 pages (references excluded).
2. Prepare the 6-minute live demo on Dec 4 at 13:00 (1 min overview, 4 min live demo, 1 min Q&A). Prof. Marios requires a live demo and does not accept pre-recorded video, so grab a Dec 4 slot on the course sheet soon. A draft script is in `01_paper_overleaf/presentation_6min.md`; double-check its wording against the table above before presenting (state that accuracy is not significantly different from MVP, mention `B4+B2`, and note offline replay). The Gradio demo is in `03_code_and_demo/demo/app.py` and supports both replay mode and live GPU mode. The 70.5 MB LoRA checkpoint needed for live GPU mode is excluded from Overleaf and the zip archive, so ask me when you need it.
3. Record a 10 to 15 minute final video and submit the 8-page PDF plus MP4 on Gradescope by Dec 4 at 23:59 (no late days). Make sure all four team members are tagged on Gradescope.

## Where everything lives

On Overleaf, `Final Report/` has the paper sources and figures, and `Final Report/data/` has the experiment data files. The local archive `VSR_Teammate_Handoff_Bundle_20261127.zip` (4.9 MB) is organized as:

- `01_paper_overleaf/`: Overleaf source files (`main.tex`, `references.bib`, `style.sty`, `figures/`), compiled `main.pdf`, and the 6-minute script draft `presentation_6min.md`. The Overleaf tree is also zipped separately as `VSR_Overleaf_Final_20261127.zip`.
- `02_experiment_data/`: split manifest `configs/splits.json`, full 1,581-sample pool `artifacts/all_candidates.jsonl` and `manifest_audit.json`, Phase 1 dev and Phase 2 holdout 3-seed logits, calibration JSONs, 3x30 latency JSON, summary CSV/JSON files, and figures. To keep the zip small, the full ~420 MB of LoRA weights (`.safetensors`) and the 9.4 MB dense attention cache (`.npz`) are excluded, while config metadata stays in the zip. All weights are backed up on Google Drive (`/content/drive/MyDrive/18794_vsr/`) and on my local machine.
- `03_code_and_demo/`: all source code, including `data/build_manifest.py`, `src/`, `scripts/` (Colab L4 drivers and job scripts), `demo/app.py`, and `tests/`.

## CPU-only local reproduction

No GPU is required. Copy `02_experiment_data/configs` and `02_experiment_data/artifacts` into the root of `03_code_and_demo/`, then run:

```bash
# Recompute all holdout metrics, McNemar p-values, Bootstrap 95% CIs, and plots
python -m src.evaluate_holdout

# Run holdout evaluator unit tests and split integrity checks
python -m pytest tests/test_holdout_eval_unit.py tests/test_phase2_holdout_integrity.py -v
```
