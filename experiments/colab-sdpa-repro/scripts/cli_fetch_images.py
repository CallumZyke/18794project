"""
在 Colab VM 上逐个补下载 ScreenSpot-Pro 缺失的图片（走 /resolve/ 直链，不走 /api/），
遇到 429 等待后重试。可以反复运行，已存在的图片跳过。
用法：colab exec -s mvp --timeout 7200 -f cli_fetch_images.py
"""

import glob
import json
import os
import time
import urllib.error
import urllib.request

DATA_DIR = "/content/data/screenspot-pro"
BASE_URL = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/main/images/"

needed = []
for path in sorted(glob.glob(f"{DATA_DIR}/annotations/*.json")):
    for item in json.load(open(path)):
        needed.append(item["img_filename"])
missing = sorted({f for f in needed if not os.path.exists(f"{DATA_DIR}/images/{f}")})
print("missing images:", len(missing), flush=True)

done, wait = 0, 5
for name in missing:
    target = f"{DATA_DIR}/images/{name}"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    while True:
        try:
            urllib.request.urlretrieve(BASE_URL + urllib.request.quote(name), target + ".part")
            os.rename(target + ".part", target)
            done += 1
            wait = 5
            break
        except urllib.error.HTTPError as e:
            if e.code != 429:
                print("HTTP", e.code, name, flush=True)
                break
            print(f"429, sleeping {wait}s (done {done}/{len(missing)})", flush=True)
            time.sleep(wait)
            wait = min(wait * 2, 300)
    if done % 100 == 0 and done:
        print(f"progress {done}/{len(missing)}", flush=True)

still = [f for f in set(needed) if not os.path.exists(f"{DATA_DIR}/images/{f}")]
print("FETCH FINISHED, still missing:", len(still), flush=True)
