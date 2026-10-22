"""Four-GPU bounded campaign, fixed development selection then one confirmation."""
import fcntl
import json
import math
import os
import signal
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from runtime import ROOT,WORK,read,write,sha,verify_frozen,verify_sources,status
from process_control import ACTIVE_CHILDREN,live_group_members,stop_owned
PYTHON=str(ROOT/'venv/bin/python')
VARIANTS=['baseline','marginal_coverage','half_crop','mean_head']

class ComputeBudgetExceeded(RuntimeError):pass

def journal(name,data):
    with (WORK/name).open('a') as f:f.write(json.dumps(data)+'\n');f.flush();os.fsync(f.fileno())

def run_jobs(jobs,remaining):
    cleanup_reserve = 20 * len(jobs)
    if remaining<=cleanup_reserve:raise ComputeBudgetExceeded('Insufficient budget including cleanup reserve')
    entries=[];logs=[];last_sample=0;started=time.monotonic()
    try:
        for job in jobs:
            prefix=f"{job['variant']}_{job['phase']}_part{job['part']}"
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(job['gpu']),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1'}
            for key in ['RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT']:env.pop(key,None)
            cmd=[PYTHON,'-B',str(WORK/'infer.py'),'--variant',job['variant'],'--phase',job['phase'],'--part',str(job['part']),'--parts',str(job['parts'])]
            log=(WORK/(prefix+'.log')).open('x');logs.append(log)
            child=subprocess.Popen(cmd,cwd=WORK,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
            ACTIVE_CHILDREN[child.pid]=child;entry=dict(job,prefix=prefix,pid=child.pid,command=cmd,start=time.monotonic(),started_at=time.time(),end=None,exit_code=None,child=child);entries.append(entry)
            journal('child_processes.jsonl',{k:v for k,v in entry.items() if k not in ['child','start','end']})
        while True:
            now=time.monotonic()
            for e in entries:
                if e['end'] is None and e['child'].poll() is not None:
                    if live_group_members(e['pid']):raise RuntimeError('Inference leader exited with active descendants')
                    e['end']=now;e['exit_code']=e['child'].returncode
                    journal('child_processes.jsonl',{'event':'exited','pid':e['pid'],'prefix':e['prefix'],'exit_code':e['exit_code'],'ended_at':time.time(),'gpu_seconds':e['end']-e['start']})
            charge=sum((e['end'] or now)-e['start'] for e in entries)
            if any(e['exit_code'] not in [None,0] for e in entries):raise RuntimeError('Inference job failed; preserving all outputs')
            if charge>=remaining-cleanup_reserve:raise ComputeBudgetExceeded('Cumulative GPU budget reached cleanup reserve')
            if all(e['end'] is not None for e in entries):break
            if now-last_sample>=5:
                status('parallel_inference',phase_name=jobs[0]['phase'],active_pids=[e['pid'] for e in entries if e['end'] is None],gpu_seconds_this_phase=charge)
                last_sample=now
            time.sleep(.25)
    finally:
        cleanup_errors=[]
        def cleanup_entry(e):
            try:
                stop_owned(e['child']);ACTIVE_CHILDREN.pop(e['pid'],None)
                return time.monotonic(),None
            except Exception as error:return time.monotonic(),str(error)
        # Stop all registered GPU groups concurrently: reserve covers n*15s,
        # rather than the triangular charge incurred by serial cleanup.
        if entries:
            with ThreadPoolExecutor(max_workers=len(entries)) as pool:
                futures=[pool.submit(cleanup_entry,e) for e in entries]
                for e,future in zip(entries,futures):
                    ended,error=future.result()
                    if error:cleanup_errors.append(error)
                    if e['end'] is None:e['end']=ended;e['exit_code']=e['child'].poll()
        charge=sum(e['end']-e['start'] for e in entries)
        for log in logs:log.close()
        journal('phase_compute.jsonl',{'phase':jobs[0]['phase'],'gpu_seconds':charge,'jobs':[{k:v for k,v in e.items() if k not in ['child','start','end']} for e in entries],'cleanup_errors':cleanup_errors,'finished_at':time.time()})
        if cleanup_errors:raise RuntimeError('Owned process cleanup failed: '+str(cleanup_errors))
    return charge

def merge(phase,variant,parts):
    records=[];inputs=[];calls=0
    for part in range(parts):
        prefix=f'{variant}_{phase}_part{part}';frozen=read(prefix+'_predictions_frozen.json');path=WORK/(prefix+'_predictions.jsonl')
        if sha(path)!=frozen['sha256'] or frozen['prereg_sha256']!=sha(WORK/'preregistration.json'):raise ValueError('Shard freeze mismatch')
        chunk=[json.loads(line) for line in path.read_text().splitlines()]
        if len(chunk)!=frozen['count']:raise ValueError('Shard count mismatch')
        records+=chunk;calls+=frozen['model_generate_calls'];inputs.append({'prefix':prefix,'freeze_sha256':sha(WORK/(prefix+'_predictions_frozen.json'))})
    expected=[row['id'] for row in read('selection.json')[phase]]
    if [r['id'] for r in records]!=expected or len(set(expected))!=len(expected):raise ValueError('Complete unique ordered coverage required')
    prefix=variant+'_'+phase
    with (WORK/(prefix+'_predictions.jsonl')).open('x') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        f.flush();os.fsync(f.fileno())
    write(prefix+'_predictions_frozen.json',{'sha256':sha(WORK/(prefix+'_predictions.jsonl')),'count':len(records),'timestamp':time.time(),'prereg_sha256':sha(WORK/'preregistration.json'),'model_generate_calls':calls,'shards':inputs})

def score_phase(phase,variants):
    # A separate process is the first consumer of annotation files.
    cmd=[PYTHON,'-B',str(WORK/'score_phase.py'),phase,*variants]
    with (WORK/(phase+'_scoring.log')).open('x') as log:
        child=subprocess.Popen(cmd,cwd=WORK,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        ACTIVE_CHILDREN[child.pid]=child
        try:
            code=child.wait(timeout=120)
            if code:raise RuntimeError('Scoring failed')
        finally:stop_owned(child);ACTIVE_CHILDREN.pop(child.pid,None)
    return read(phase+'_batch_metrics.json')

def choose(metrics):
    # Concrete aggregate format is verified by synthetic controller tests.
    eligible=[]
    for name in VARIANTS[1:]:
        m=metrics['variants'][name]
        if m['net_gain']>0 and m['variant_hits']>=m['full_hits'] and all(m['by_dev_partition'][key]['net_gain']>=0 for key in ['old64','new128']):
            eligible.append(name)
    winner=min(eligible,key=lambda n:(-metrics['variants'][n]['variant_hits'],metrics['variants'][n]['losses'],read(n+'_dev_predictions_frozen.json')['model_generate_calls'],VARIANTS.index(n))) if eligible else None
    return {'dev_gate_passed':winner is not None,'selected_variant':winner,'eligible_variants':eligible,'prereg_sha256':sha(WORK/'preregistration.json'),'dev_batch_metrics_sha256':sha(WORK/'dev_batch_metrics.json'),'timestamp':time.time()}

def main():
    def interrupt(sig,frame):raise RuntimeError('Controller interrupted '+str(sig))
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    lock=(WORK/'controller.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write('execution.claim',{'pid':os.getpid(),'time':time.time()})
    started=time.time();result={'status':'needs_review','started_at':started,'gpu_seconds':0,'dev':None,'sealed':None,'pro':'not_run','goal_achieved':False}
    try:
        verify_frozen();verify_sources()
        monitor=subprocess.Popen([PYTHON,'-B',str(WORK/'telemetry.py')],cwd=WORK,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        ACTIVE_CHILDREN[monitor.pid]=monitor
        jobs=[{'phase':'dev','variant':v,'gpu':i,'part':0,'parts':1} for i,v in enumerate(VARIANTS)]
        result['gpu_seconds']+=run_jobs(jobs,3600)
        for v in VARIANTS:merge('dev',v,1)
        result['dev']=score_phase('dev',VARIANTS)
        decision=choose(result['dev']);write('selection_decision.json',decision)
        if decision['dev_gate_passed']:
            winner=decision['selected_variant']
            jobs=[{'phase':'sealed','variant':v,'gpu':2*j+i,'part':i,'parts':2} for j,v in enumerate(['baseline',winner]) for i in range(2)]
            result['gpu_seconds']+=run_jobs(jobs,3600-result['gpu_seconds'])
            for v in ['baseline',winner]:merge('sealed',v,2)
            result['sealed']=score_phase('sealed',['baseline',winner]);m=result['sealed']['variants'][winner]
            passed=m['net_gain']>0 and m['exact_one_sided_p']<=.05 and m['variant_hits']>=m['full_hits'] and m['crop_recoveries_when_full_wrong']>0
            write('confirmation_decision.json',{'passed':passed,'winner':winner,'prereg_sha256':sha(WORK/'preregistration.json'),'sealed_batch_metrics_sha256':sha(WORK/'sealed_batch_metrics.json'),'timestamp':time.time(),'pro_requires_separate_actual_implementation_freeze_and_audit':True})
            result['status']='needs_pro_review' if passed else 'completed_confirmation_gate_failed'
        else:result['status']='completed_dev_gate_failed'
        verify_frozen();verify_sources()
    except ComputeBudgetExceeded as error:result.update(status='budget_exhausted',error=str(error))
    except BaseException as error:result['error']=str(error);traceback.print_exc()
    finally:
        cleanup=[]
        for child in list(ACTIVE_CHILDREN.values()):
            try:stop_owned(child);ACTIVE_CHILDREN.pop(child.pid,None)
            except Exception as error:cleanup.append(str(error))
        if cleanup:result.update(status='needs_review',cleanup_errors=cleanup)
        if (WORK/'phase_compute.jsonl').exists():result['gpu_seconds']=sum(json.loads(line)['gpu_seconds'] for line in (WORK/'phase_compute.jsonl').read_text().splitlines())
        result.update(finished_at=time.time(),wall_seconds=time.time()-started,active_pids=[pid for child in ACTIVE_CHILDREN.values() for pid in live_group_members(child.pid)],prereg_sha256=sha(WORK/'preregistration.json'))
        write('worker_result.json',result);status(result['status'],active_pids=result['active_pids'],gpu_seconds=result['gpu_seconds'],error=result.get('error'))
if __name__=='__main__':main()
