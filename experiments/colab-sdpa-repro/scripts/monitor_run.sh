#!/bin/bash
# 本地监控 Colab 上的全集运行：每 5 分钟打印进度、下载已完成的结果，看到 ALL DONE 后退出。
# 用法：caffeinate -i bash monitor_run.sh
export PATH="$HOME/.local/bin:$PATH"
SESSION=mvp
RUN_NAME=Qwen3-VL-8B-Instruct_k2_sdpa
LOCAL_DIR="$(cd "$(dirname "$0")" && pwd)/results/$RUN_NAME"
mkdir -p "$LOCAL_DIR"

while true; do
  echo "=== $(date '+%H:%M') ==="
  echo "import subprocess; print(subprocess.run('tail -4 /content/full_run.log; ls /content/results/$RUN_NAME', shell=True, capture_output=True, text=True).stdout)" \
    | colab exec -s $SESSION --timeout 60 < /dev/stdin > /tmp/colab_monitor.txt 2>&1
  cat /tmp/colab_monitor.txt | grep -a -v "^\[colab\]"
  for f in $(grep -a -o '[a-z_]*\.json' /tmp/colab_monitor.txt | sort -u); do
    if [ ! -f "$LOCAL_DIR/$f" ]; then
      colab download -s $SESSION "/content/results/$RUN_NAME/$f" "$LOCAL_DIR/$f" < /dev/null > /dev/null 2>&1 && echo "downloaded $f"
    fi
  done
  if grep -a -q "ALL DONE" /tmp/colab_monitor.txt; then
    colab download -s $SESSION "/content/logs/$RUN_NAME/timing.csv" "$LOCAL_DIR/timing.csv" < /dev/null > /dev/null 2>&1
    echo "RUN FINISHED: $(ls "$LOCAL_DIR"/*.json | wc -l) result files in $LOCAL_DIR"
    break
  fi
  sleep 300
done
