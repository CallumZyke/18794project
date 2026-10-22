"""
把 Colab 运行产生的 26 个逐应用结果 JSON（MVP 官方脚本的输出格式）整理成一个精简的 predictions.jsonl，
并记录原始文件的 SHA256。只读已有文件，不加载模型、不跑 GPU。

用法：
  python export_predictions.py --raw-dir <26 个应用结果 JSON 所在目录> \
      --annotation-dir <ScreenSpot-Pro annotations 目录> --out results/predictions.jsonl
"""

import argparse
import glob
import hashlib
import json
import os


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--annotation-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    # 原始标注：取截图尺寸，用来算目标相对大小
    image_sizes = {}
    for path in glob.glob(os.path.join(args.annotation_dir, "*.json")):
        with open(path) as f:
            for item in json.load(f):
                image_sizes[item["id"]] = item["img_size"]

    rows = []
    raw_hashes = {}
    for path in sorted(glob.glob(os.path.join(args.raw_dir, "*.json"))):
        raw_hashes[os.path.basename(path)] = sha256_of(path)
        with open(path) as f:
            data = json.load(f)
        assert data["max_subimage_inferences"] == 2
        for r in data["detailed_results"]:
            rows.append({
                "case_id": r["id"],
                "image_filename": r["filename"],
                "instruction": r["instruction"],
                "group": r["group"],
                "ui_type": r["ui_type"],
                "img_size": image_sizes[r["id"]],
                "bbox_xyxy": r["target_bbox"],
                "full_image": {
                    "point": r["full_image_prediction"]["point"],
                    "correct": r["full_image_prediction"]["in_bbox"],
                    "raw_output": r["full_image_prediction"]["output"],
                },
                "subimages": [
                    {"region": s["region"], "point": s["point"], "correct": s["in_bbox"],
                     "coverage": s["coverage"], "raw_output": s["output"]}
                    for s in r["subimage_predictions"]
                ],
                "final": {
                    "point": r["final_prediction"]["point"],
                    "correct": r["final_prediction"]["in_bbox"],
                },
                "any_candidate_correct": r["any_correct"],
                "generate_calls_counted_by_mvp": r["inference_count"],
            })

    ids = [row["case_id"] for row in rows]
    assert len(ids) == len(set(ids)) == 1581, f"expected 1581 unique cases, got {len(ids)}"
    rows.sort(key=lambda row: row["case_id"])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with open(os.path.join(os.path.dirname(args.out), "raw_result_sha256.json"), "w") as f:
        json.dump(raw_hashes, f, indent=2, sort_keys=True)
    print(f"wrote {len(rows)} cases to {args.out}")


if __name__ == "__main__":
    main()
