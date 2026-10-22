"""
在 Colab VM 上跑 MVP baseline（用 colab CLI 执行：colab exec -s mvp -f cli_run.py）

- SMOKE_TEST = True：只跑第一个应用的前 5 条，看流程是否正常、每条几秒
- SMOKE_TEST = False：逐个应用跑全集，结果存到 /content/results/<RUN_NAME>/<应用>.json，
  已存在的应用自动跳过（同一个 VM 上中断后可以续跑）
本地用 colab download 把结果拉回来。
"""

import csv
import glob
import json
import os
import shutil
import subprocess
import time

SMOKE_TEST = os.environ.get("SMOKE", "1") == "1"   # 全集：SMOKE=0 python cli_run.py
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
MAX_INFERENCES = 2
ATTN_LAYER = 24
NUM_SHARDS = 1
SHARD_INDEX = 0

DATA_DIR = "/content/data/screenspot-pro"
MODEL_DIR = "/content/models/" + MODEL_ID.split("/")[-1]
RUN_NAME = f"{MODEL_ID.split('/')[-1]}_k{MAX_INFERENCES}_sdpa"
RESULT_DIR = f"/content/results/{RUN_NAME}"
LOG_DIR = f"/content/logs/{RUN_NAME}"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def run_one(annotation_path, out_path, log_path, max_samples=None):
    """把一个应用的标注单独放进临时目录，调用一次官方脚本，结果复制到 out_path。"""
    work_dir = "/content/tmp_ann"
    shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir)
    items = json.load(open(annotation_path))
    # 图片还没下载完的样本先跳过（不计入准确率），打印出来提醒
    present = [it for it in items if os.path.exists(f"{DATA_DIR}/images/{it['img_filename']}")]
    if len(present) < len(items):
        print(f"  {os.path.basename(annotation_path)}: {len(items) - len(present)} images missing, skipped", flush=True)
    items = present
    if not items:
        return None
    if max_samples is not None:
        items = items[:max_samples]
    json.dump(items, open(f"{work_dir}/part.json", "w"))

    shutil.rmtree("/content/MVP/sspro_rst", ignore_errors=True)
    command = [
        "torchrun", "--nproc_per_node=1", "mvp_sspro_qwen3vl.py",
        "--attn_layer", str(ATTN_LAYER),
        "--target_token_id", ",",
        "--max_inferences", str(MAX_INFERENCES),
        "--json_file_dir", work_dir,
        "--base_image_dir", f"{DATA_DIR}/images",
        "--model_path", MODEL_DIR,
        "--batch_size", "1",
        "--num_workers", "2",
    ]
    start = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.run(command, cwd="/content/MVP", stdout=log, stderr=subprocess.STDOUT)
    seconds = time.time() - start

    produced = glob.glob("/content/MVP/sspro_rst/*.json")
    if proc.returncode != 0 or not produced:
        print("FAILED, last 40 log lines from", log_path, flush=True)
        print("".join(open(log_path).readlines()[-40:]), flush=True)
        return None
    shutil.copy(produced[0], out_path)
    return len(items), seconds, json.load(open(out_path))["summary"]


all_files = sorted(glob.glob(f"{DATA_DIR}/annotations/*.json"))

if SMOKE_TEST:
    out_path = f"{LOG_DIR}/smoke_test_result.json"
    result = None
    for path in all_files:
        result = run_one(path, out_path, f"{LOG_DIR}/smoke_test.log", max_samples=5)
        if result:
            break
    if result:
        n, seconds, summary = result
        print(f"SMOKE OK: {n} samples in {seconds:.0f}s (incl. model load), ~{seconds / n:.1f}s/sample")
        print("single acc:", summary["full_accuracy"], "MVP acc:", summary["final_accuracy"])
        for r in json.load(open(out_path))["detailed_results"]:
            print(r["instruction"][:40], "| bbox", r["target_bbox"],
                  "| single", r["full_image_prediction"]["point"], r["full_image_prediction"]["in_bbox"],
                  "| MVP", r["final_prediction"]["point"], r["final_prediction"]["in_bbox"])
else:
    my_files = all_files[SHARD_INDEX::NUM_SHARDS]
    print(f"{len(my_files)} apps in this shard", flush=True)
    for path in my_files:
        app = os.path.basename(path).replace(".json", "")
        out_path = f"{RESULT_DIR}/{app}.json"
        if os.path.exists(out_path):
            print("skip (done):", app, flush=True)
            continue
        result = run_one(path, out_path, f"{LOG_DIR}/{app}.log")
        if result is None:
            print("FAILED app, continue:", app, flush=True)
            continue
        n, seconds, summary = result
        print(f"{app}: {n} samples, {seconds / 60:.1f} min, single {summary['full_accuracy']:.3f}, MVP {summary['final_accuracy']:.3f}", flush=True)
        with open(f"{LOG_DIR}/timing.csv", "a", newline="") as f:
            csv.writer(f).writerow([app, n, round(seconds), summary["full_accuracy"], summary["final_accuracy"]])
    print("ALL DONE", flush=True)
