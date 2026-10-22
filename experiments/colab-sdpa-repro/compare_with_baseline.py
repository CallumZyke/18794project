"""
把 Colab（A100、sdpa、单卡）运行的 MVP 最终预测，与仓库已接受 baseline（H100、flash-attn、两卡，1025/1581）逐条对比。

仓库公开文件里只有 centroid-v1 导出的 1255 条 baseline 坐标（centroid 改变了坐标的 case）；
其余 326 条只公开了汇总计数（unchanged_both_correct / unchanged_both_wrong）。
因此逐条对比限于这 1255 条，其余 326 条只做计数核对。只读文件，不跑模型。
输出 results/baseline_comparison.json。
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PRED = os.path.join(HERE, "results", "predictions.jsonl")
CENTROID = os.path.join(REPO, "results", "centroid_case_changes.json")
SUMMARY = os.path.join(REPO, "results", "summary.json")
OUT = os.path.join(HERE, "results", "baseline_comparison.json")


def hit(point, bbox):
    x, y = point
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def main():
    ours = {}
    for line in open(PRED):
        r = json.loads(line)
        ours[r["case_id"]] = r
    cases = json.load(open(CENTROID))["cases"]
    repo_summary = json.load(open(SUMMARY))

    same_point = 0
    distances = []
    both_right = both_wrong = only_repo_right = only_colab_right = 0
    flipped_cases = []
    for c in cases:
        r = ours[c["case_id"]]
        assert r["bbox_xyxy"] == c["bbox_xyxy"], c["case_id"]
        theirs = [float(v) for v in c["baseline_point"]]
        mine = [float(v) for v in r["final"]["point"]]
        if theirs == mine:
            same_point += 1
        else:
            distances.append(((theirs[0] - mine[0]) ** 2 + (theirs[1] - mine[1]) ** 2) ** 0.5)
        repo_ok = c["baseline_correct"]
        colab_ok = hit(r["final"]["point"], r["bbox_xyxy"])
        if repo_ok and colab_ok:
            both_right += 1
        elif not repo_ok and not colab_ok:
            both_wrong += 1
        else:
            if repo_ok:
                only_repo_right += 1
            else:
                only_colab_right += 1
            flipped_cases.append({"case_id": c["case_id"], "instruction": c["instruction"],
                                  "repo_point": c["baseline_point"], "colab_point": r["final"]["point"],
                                  "repo_correct": repo_ok, "colab_correct": colab_ok,
                                  "bbox_xyxy": c["bbox_xyxy"]})

    # 其余 326 条：仓库只公开计数
    listed = {c["case_id"] for c in cases}
    rest = [r for cid, r in ours.items() if cid not in listed]
    rest_colab_correct = sum(hit(r["final"]["point"], r["bbox_xyxy"]) for r in rest)
    cen = repo_summary["experiments"]["centroid"]
    rest_repo_correct = cen["unchanged_both_correct"]

    distances.sort()
    result = {
        "purpose": "Cross-environment agreement of MVP final predictions; not used to select methods",
        "colab_total_correct": sum(hit(r["final"]["point"], r["bbox_xyxy"]) for r in ours.values()),
        "repo_total_correct": repo_summary["accepted_pro_baseline"]["correct"],
        "per_case_compared": len(cases),
        "identical_final_point": same_point,
        "different_final_point": len(distances),
        "displacement_px_when_different": {
            "median": round(distances[len(distances) // 2], 1) if distances else 0,
            "p90": round(distances[int(len(distances) * 0.9)], 1) if distances else 0,
            "max": round(distances[-1], 1) if distances else 0,
        },
        "correctness": {"both_correct": both_right, "both_wrong": both_wrong,
                        "repo_only_correct": only_repo_right, "colab_only_correct": only_colab_right},
        "remaining_cases_count_only": {"count": len(rest), "repo_correct": rest_repo_correct,
                                       "colab_correct": rest_colab_correct},
        "flipped_cases": flipped_cases,
    }
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps({k: v for k, v in result.items() if k != "flipped_cases"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
