import hashlib,json,os,time
from pathlib import Path
ROOT=Path('/tmp/mvp-repro-20261021')
WORK=ROOT/'development/context-v1'
REPO=ROOT/'repo'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,value):
    p=WORK/name
    with p.open('x') as f:
        json.dump(value,f,indent=2,ensure_ascii=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
def read(name): return json.loads((WORK/name).read_text())
def status(phase,**kw):
    p=WORK/'status.tmp'
    p.write_text(json.dumps(dict(phase=phase,timestamp=time.time(),pid=os.getpid(),**kw),indent=2)+'\n')
    p.replace(WORK/'status.json')
def verify_sources():
    expected=read('original_source_hashes.json')
    actual={p:sha(REPO/p) for p in expected}
    if actual!=expected: raise RuntimeError('Original source hashes changed')
    return actual
