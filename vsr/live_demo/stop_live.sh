#!/usr/bin/env bash
# Stop a running live_demo.py cleanly: SIGINT to the process listening on the port (default 8765),
# which tells both GPU workers to exit and frees the GPUs.
PORT="${1:-8765}"
PID=$(ss -ltnp 2>/dev/null | grep -E ":${PORT}\b" | grep -o "pid=[0-9]*" | head -1 | cut -d= -f2)
if [ -z "$PID" ]; then
  echo "nothing is listening on port ${PORT}"
  exit 0
fi
ps -o pid,args -p "$PID"
kill -INT "$PID"
for _ in $(seq 1 20); do
  if ! ps -p "$PID" > /dev/null; then
    echo "stopped (pid ${PID})"
    exit 0
  fi
  sleep 0.5
done
echo "pid ${PID} did not exit after SIGINT; sending SIGTERM"
kill -TERM "$PID"
