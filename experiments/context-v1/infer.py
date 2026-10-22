"""Label-free inference, baseline stage fully completed before context stage."""
import sys,os,json,time,traceback,fcntl
from common import *
from method import expand,select,sanitize,parseable

def append(f,row):
    f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())

def main(split):
    lock=(WORK/('inference-'+split+'.lock')).open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (WORK/(split+'.claim')).open('x').write(str(os.getpid()))
    verify_sources()
    for p,h in read('preregistration.json')['implementation_sha256'].items():
        assert sha(WORK/p)==h, p
    rows=read('selection.json')[split]
    sys.path.insert(0,str(REPO))
    import mvp_sspro_qwen3vl as u
    from PIL import Image
    import torch
    model_path=str(ROOT/'models/Qwen3-VL-8B-Instruct')
    config=u.Qwen3VLConfig.from_pretrained(model_path)
    config.target_token_id=',';config.target_layer_idx=24
    model=u.Qwen3VLForConditionalGeneration.from_pretrained(model_path,config=config,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',device_map='cuda:0')
    model.eval()
    processor=u.AutoProcessor.from_pretrained(model_path,min_pixels=3136,max_pixels=4096*2160)
    device='cuda:0'
    records=[];start=time.monotonic()
    with (WORK/(split+'_baseline.jsonl')).open('x') as journal:
        for i,r in enumerate(rows):
            t=time.monotonic()
            assert sha(r['img_filename'])==r['encoded_sha256']
            data={k:r[k] for k in ['id','img_filename','instruction','platform','ui_type']}
            data['bbox']=[-1000000,-1000000,-999999,-999999]
            result=u.process_single_image(data,model,processor,'',device,max_inferences=2,consistency_threshold=14)
            if result is None:raise RuntimeError('Upstream infrastructure failure: '+r['id'])
            record=dict(id=r['id'],baseline=sanitize(result),baseline_seconds=time.monotonic()-t)
            append(journal,record);records.append(record)
            status(split+'_baseline',active_pids=[os.getpid()],completed=i+1,total=len(rows))
    write(split+'_baseline_frozen.json',dict(sha256=sha(WORK/(split+'_baseline.jsonl')),timestamp=time.time(),count=len(records)))
    # No new context inference until every selected baseline prediction is durable.
    with (WORK/(split+'_predictions.jsonl')).open('x') as journal:
        for i,(r,record) in enumerate(zip(rows,records)):
            t=time.monotonic(); b=record['baseline'];old=b['subimage_predictions']
            point=b['final_prediction']['point']; context=None; reason='no_first_crop'
            if old:
                region=expand(old[0]['region'],r['width'],r['height'])
                if region==[0,0,r['width'],r['height']]:reason='full_image_context'
                elif any(region==p['region'] for p in old):reason='duplicate_old_crop'
                else:
                    with Image.open(r['img_filename']) as im:
                        p,text=u.process_single_subimage(im.crop(region),r['instruction'],processor,model,device,region[0],region[1],resize=True)
                    point,reason=select(b,p,text)
                    context=dict(region=region,point=p,output=text,parseable=parseable(text))
            append(journal,dict(**record,context=context,variant_point=point,reason=reason,context_seconds=time.monotonic()-t))
            status(split+'_context',active_pids=[os.getpid()],completed=i+1,total=len(rows))
    write(split+'_predictions_frozen.json',dict(sha256=sha(WORK/(split+'_predictions.jsonl')),timestamp=time.time(),count=len(rows),inference_seconds=time.monotonic()-start,peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),original_sources_unchanged=verify_sources()))
if __name__=='__main__':
    try:main(sys.argv[1])
    except BaseException:
        traceback.print_exc();raise
