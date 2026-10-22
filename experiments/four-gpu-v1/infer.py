"""One isolated, frozen, label-free inference shard on its assigned GPU."""
import argparse
import fcntl
import json
import os
import sys
import time
from runtime import ROOT,REPO,WORK,MODEL,read,write,sha,verify_frozen,verify_sources,whitelist
from variants import variant_context

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['dev','sealed'],required=True);parser.add_argument('--variant',required=True);parser.add_argument('--part',type=int,default=0);parser.add_argument('--parts',type=int,default=1)
    args=parser.parse_args();prefix=f'{args.variant}_{args.phase}_part{args.part}'
    lock=(WORK/(prefix+'.lock')).open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(prefix+'.claim',{'pid':os.getpid(),'time':time.time()})
    prereg=verify_frozen();before=verify_sources()
    if args.variant not in prereg['variants']:raise ValueError('Unregistered variant')
    if args.phase=='sealed':
        decision=read('selection_decision.json')
        if not decision['dev_gate_passed'] or args.variant not in ['baseline',decision['selected_variant']] or decision['prereg_sha256']!=sha(WORK/'preregistration.json'):raise ValueError('Sealed phase not authorized')
    rows=read('selection.json')[args.phase]
    if not 0<=args.part<args.parts:raise ValueError('Invalid shard')
    lo=len(rows)*args.part//args.parts;hi=len(rows)*(args.part+1)//args.parts;rows=rows[lo:hi]
    sys.path.insert(0,str(REPO))
    import mvp_sspro_qwen3vl as upstream
    import torch
    config=upstream.Qwen3VLConfig.from_pretrained(str(MODEL));config.target_token_id=',';config.target_layer_idx=24
    model=upstream.Qwen3VLForConditionalGeneration.from_pretrained(str(MODEL),config=config,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',device_map='cuda:0');model.eval()
    processor=upstream.AutoProcessor.from_pretrained(str(MODEL),min_pixels=3136,max_pixels=4096*2160)
    calls=0;first_generate_at=None;generate=model.generate
    def counted(*a,**kw):
        nonlocal calls,first_generate_at
        if first_generate_at is None:first_generate_at=time.time()
        calls+=1;return generate(*a,**kw)
    model.generate=counted
    with variant_context(upstream,args.variant) as adapter:
        with (WORK/(prefix+'_predictions.jsonl')).open('x') as out:
            for index,row in enumerate(rows):
                if sha(row['img_filename'])!=row['encoded_sha256']:raise ValueError('Image changed: '+row['id'])
                data={k:row[k] for k in ['id','img_filename','instruction','platform','ui_type']};data['bbox']=[-1000000,-1000000,-999999,-999999]
                started=time.time();result=upstream.process_single_image(data,model,processor,'','cuda:0',max_inferences=2,consistency_threshold=14)
                if result is None:raise RuntimeError('Baseline infrastructure failure: '+row['id'])
                torch.cuda.synchronize()
                record={'id':row['id'],'result':whitelist(result),'started_at':started,'finished_at':time.time(),'calls_cumulative':calls,'job_prefix':prefix}
                out.write(json.dumps(record,ensure_ascii=False)+'\n');out.flush();os.fsync(out.fileno())
                (WORK/(prefix+'_status.json')).write_text(json.dumps({'completed':index+1,'total':len(rows),'pid':os.getpid(),'time':time.time(),'variant':args.variant,'phase':args.phase}))
        adapter_metadata=adapter
    verify_frozen();after=verify_sources()
    write(prefix+'_predictions_frozen.json',{'sha256':sha(WORK/(prefix+'_predictions.jsonl')),'count':len(rows),'timestamp':time.time(),'first_generate_at':first_generate_at,'model_generate_calls':calls,'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'source_before':before,'source_after':after,'prereg_sha256':sha(WORK/'preregistration.json'),'variant':args.variant,'phase':args.phase,'part':args.part,'parts':args.parts,'assigned_cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'adapter':adapter_metadata})
if __name__=='__main__':main()
