"""
在 Colab VM 上准备环境（用 colab CLI 执行：colab exec -s mvp -f cli_setup.py）

做的事：
  1. 检查 GPU（要求支持 bf16：A100 / L4）
  2. 下载 MVP 官方代码，把 flash_attention_2 换成 sdpa（免装 flash-attn）
  3. 安装 transformers==4.57.1、qwen-vl-utils
  4. 下载 ScreenSpot-Pro 和模型到 /content
"""

import glob
import json
import os
import subprocess

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
ATTN_IMPL = "sdpa"
DATA_DIR = "/content/data/screenspot-pro"
MODEL_DIR = "/content/models/" + MODEL_ID.split("/")[-1]

import torch
assert torch.cuda.is_available(), "没有 GPU"
print("GPU:", torch.cuda.get_device_name(0), "bf16:", torch.cuda.is_bf16_supported())
assert torch.cuda.is_bf16_supported(), "这张卡不支持 bf16，请用 A100 或 L4"

if not os.path.exists("/content/MVP"):
    subprocess.run(["git", "clone", "-q", "https://github.com/ZJUSCL/MVP.git", "/content/MVP"], check=True)

script_path = "/content/MVP/mvp_sspro_qwen3vl.py"
src = open(script_path).read()
src = src.replace('attn_implementation="flash_attention_2"', f'attn_implementation="{ATTN_IMPL}"')
open(script_path, "w").write(src)
print([line.strip() for line in src.splitlines() if "attn_implementation" in line])

subprocess.run(["pip", "install", "-q", "transformers==4.57.1", "qwen-vl-utils", "accelerate", "huggingface_hub"], check=True)

from huggingface_hub import snapshot_download
snapshot_download("likaixin/ScreenSpot-Pro", repo_type="dataset", local_dir=DATA_DIR)
snapshot_download(MODEL_ID, local_dir=MODEL_DIR)

ann_files = sorted(glob.glob(f"{DATA_DIR}/annotations/*.json"))
total = sum(len(json.load(open(p))) for p in ann_files)
config = json.load(open(f"{MODEL_DIR}/config.json"))
print(len(ann_files), "apps,", total, "samples; LM layers:", config.get("text_config", config).get("num_hidden_layers"))
print("SETUP DONE")
