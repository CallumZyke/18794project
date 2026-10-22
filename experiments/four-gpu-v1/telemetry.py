"""Read-only GPU samples, isolated from the compute-budget control loop."""
import json,subprocess,time
from pathlib import Path
work=Path(__file__).resolve().parent
with (work/'gpu_telemetry.jsonl').open('x') as f:
    while True:
        t=time.time()
        try:
            r=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,utilization.memory,memory.used,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=2)
            row={'timestamp':t,'csv':r.stdout,'returncode':r.returncode}
        except subprocess.TimeoutExpired:row={'timestamp':t,'error':'nvidia-smi timeout'}
        f.write(json.dumps(row)+'\n');f.flush();time.sleep(3)
