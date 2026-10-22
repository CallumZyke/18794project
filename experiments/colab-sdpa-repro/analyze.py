"""
单视角 / MVP / oracle 的描述性分析（ScreenSpot-Pro 全集 1581 条）。

只读 results/predictions.jsonl；命中判定按原始 bbox 重新计算（包含边界），
并与运行时记录的 correct 字段核对。输出 results/analysis_summary.json。
这是对已完成预测的事后描述，不用于选择或调整任何方法。
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PRED = os.path.join(HERE, "results", "predictions.jsonl")
OUT = os.path.join(HERE, "results", "analysis_summary.json")

# MVP README 中 Qwen3VL-8B 的数字（单视角 / MVP），只作参照
PAPER = {"Dev": (52.8, 61.5), "Creative": (49.1, 60.2), "CAD": (49.0, 61.3),
         "Scientific": (56.7, 67.3), "Office": (75.2, 82.6), "OS": (50.5, 62.8),
         "Overall": (55.0, 65.3)}


def hit(point, bbox):
    x, y = point
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def size_bucket(row):
    w, h = row["img_size"]
    x1, y1, x2, y2 = row["bbox_xyxy"]
    ratio = (x2 - x1) * (y2 - y1) / (w * h)
    if ratio < 0.0005:
        return "tiny (<0.05%)"
    if ratio < 0.002:
        return "small (0.05-0.2%)"
    return "large (>0.2%)"


def table(rows, key):
    out = {}
    for r in rows:
        k = key(r)
        t = out.setdefault(k, {"count": 0, "single": 0, "mvp": 0, "oracle": 0})
        t["count"] += 1
        t["single"] += r["_single"]
        t["mvp"] += r["_mvp"]
        t["oracle"] += r["_oracle"]
    for t in out.values():
        for m in ["single", "mvp", "oracle"]:
            t[m + "_pct"] = round(100 * t[m] / t["count"], 2)
    return dict(sorted(out.items()))


def main():
    rows = [json.loads(line) for line in open(PRED)]
    mismatches = 0
    for r in rows:
        r["_single"] = hit(r["full_image"]["point"], r["bbox_xyxy"])
        r["_mvp"] = hit(r["final"]["point"], r["bbox_xyxy"])
        cands = [r["full_image"]["point"]] + [s["point"] for s in r["subimages"]]
        r["_oracle"] = any(hit(p, r["bbox_xyxy"]) for p in cands)
        mismatches += (r["_single"] != r["full_image"]["correct"]) + (r["_mvp"] != r["final"]["correct"]) \
            + (r["_oracle"] != r["any_candidate_correct"])

    flips = {
        "single_wrong_mvp_right": sum(1 for r in rows if not r["_single"] and r["_mvp"]),
        "single_right_mvp_wrong": sum(1 for r in rows if r["_single"] and not r["_mvp"]),
        "candidate_right_but_mvp_wrong": sum(1 for r in rows if r["_oracle"] and not r["_mvp"]),
    }
    summary = {
        "purpose": "Descriptive analysis of completed Colab predictions; not used to select methods",
        "total": len(rows),
        "recomputed_vs_logged_correctness_mismatches": mismatches,
        "overall": table(rows, lambda r: "Overall")["Overall"],
        "by_group": table(rows, lambda r: r["group"]),
        "by_ui_type": table(rows, lambda r: r["ui_type"]),
        "by_target_size": table(rows, size_bucket),
        "single_vs_mvp_flips": flips,
        "paper_qwen3vl8b_single_mvp_pct": PAPER,
    }
    with open(OUT, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    o = summary["overall"]
    print(f"total {len(rows)}, recomputed-vs-logged mismatches {mismatches}")
    print(f"single {o['single']}/{o['count']} ({o['single_pct']}%), MVP {o['mvp']} ({o['mvp_pct']}%), oracle {o['oracle']} ({o['oracle_pct']}%)")
    for name in ["by_group", "by_ui_type", "by_target_size"]:
        print(f"\n{name}")
        for k, t in summary[name].items():
            paper = PAPER.get(k)
            extra = f"   paper {paper[0]} / {paper[1]}" if paper else ""
            print(f"  {k:<20} n={t['count']:<5} single {t['single_pct']:>6} MVP {t['mvp_pct']:>6} oracle {t['oracle_pct']:>6}{extra}")
    print("\nflips", flips)


if __name__ == "__main__":
    main()
