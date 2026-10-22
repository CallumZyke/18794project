"""
为 midterm 报告生成图表数据和图（只读 experiments/colab-sdpa-repro/results/predictions.jsonl）。
运行：uv run --no-project --with matplotlib python report/midterm/make_figures.py

成本口径：每条样本的 generate 调用次数。
  单视角 = 1；MVP(K=2) = 全图 1 + 注意力 1 + 子图 2 = 4
  一致性触发（事后分析）：全图 + 注意力 + 第 1 个子图 = 3，若与全图点不一致再跑第 2 个子图 = 4
这是对已完成预测的事后描述，不用于选择方法或参数。
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PRED = os.path.join(HERE, "..", "..", "experiments", "colab-sdpa-repro", "results", "predictions.jsonl")
rows = [json.loads(line) for line in open(PRED)]
n = len(rows)


def consistent(p, q, t):
    return abs(p[0] - q[0]) <= t and abs(p[1] - q[1]) <= t


curve = []
for t in [0, 5, 10, 14, 20, 30, 50, 100, 200, 10**9]:
    correct = calls = 0
    for r in rows:
        if consistent(r["full_image"]["point"], r["subimages"][0]["point"], t):
            correct += r["full_image"]["correct"]
            calls += 3
        else:
            correct += r["final"]["correct"]
            calls += 4
    curve.append((t, calls / n, 100 * correct / n))

single = 100 * sum(r["full_image"]["correct"] for r in rows) / n
mvp = 100 * sum(r["final"]["correct"] for r in rows) / n
oracle = 100 * sum(r["any_candidate_correct"] for r in rows) / n

for t, c, a in curve:
    print(f"threshold {t:>10}: avg calls {c:.2f}, acc {a:.2f}")

plt.figure(figsize=(4.6, 3.0))
plt.plot([c for _, c, _ in curve], [a for _, _, a in curve], "o-", color="#2a78d6", ms=4,
         label="agreement-gated MVP (post-hoc)")
plt.scatter([1], [single], color="#eb6834", zorder=3, label=f"single view ({single:.1f})")
plt.scatter([4], [mvp], color="#1baf7a", zorder=3, label=f"MVP, K=2 ({mvp:.1f})")
plt.axhline(oracle, color="gray", ls="--", lw=1, label=f"oracle over candidates ({oracle:.1f})")
plt.xlabel("generate calls per sample")
plt.ylabel("ScreenSpot-Pro accuracy (%)")
plt.xlim(0.5, 4.5)
plt.legend(fontsize=7, loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(HERE, "figures", "accuracy_vs_calls.pdf"))
print("saved figures/accuracy_vs_calls.pdf")
