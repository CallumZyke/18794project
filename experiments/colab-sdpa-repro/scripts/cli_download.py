"""
在 Colab VM 上下载 ScreenSpot-Pro 和模型，遇到 Hugging Face 限流（HTTP 429）就等待后重试。
用法：colab exec -s mvp --timeout 5400 -f cli_download.py
已下载的文件会跳过，可以反复运行。
"""

import time
from huggingface_hub import snapshot_download

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
DATA_DIR = "/content/data/screenspot-pro"
MODEL_DIR = "/content/models/" + MODEL_ID.split("/")[-1]

jobs = [
    ("dataset", "likaixin/ScreenSpot-Pro", DATA_DIR),
    ("model", MODEL_ID, MODEL_DIR),
]

for repo_type, repo_id, local_dir in jobs:
    for attempt in range(1, 31):
        try:
            snapshot_download(repo_id, repo_type=repo_type, local_dir=local_dir, max_workers=2)
            print(f"DONE {repo_id}", flush=True)
            break
        except Exception as e:
            wait = min(60 * attempt, 300)
            print(f"{repo_id} attempt {attempt} failed ({type(e).__name__}), waiting {wait}s", flush=True)
            time.sleep(wait)
    else:
        print(f"GAVE UP {repo_id}", flush=True)

print("DOWNLOAD SCRIPT FINISHED", flush=True)
