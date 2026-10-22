"""Separate inclusive bbox scoring only after predictions have been frozen."""
import sys,math,collections
from common import *
def main(split):
    frozen=read(split+'_predictions_frozen.json')
    assert sha(WORK/(split+'_predictions.jsonl'))==frozen['sha256']
    rows=read('selection.json')[split]
    predictions=[json.loads(l) for l in (WORK/(split+'_predictions.jsonl')).read_text().splitlines()]
    assert len(predictions)==len(rows) and len(set(p['id'] for p in predictions))==len(rows)
    assert [p['id'] for p in predictions]==[r['id'] for r in rows]
    pool=json.loads((ROOT/'development/screenspot-v2-v1/pool_manifest.json').read_text())
    assert sha(ROOT/'development/screenspot-v2-v1/pool_manifest.json')==read('eligibility.json')['pool_sha256']
    labels=[];bc=vc=g=l=0
    def hit(p,b):return len(p)==2 and all(math.isfinite(x) for x in p) and b[0]<=p[0]<=b[2] and b[1]<=p[1]<=b[3]
    from method import parseable
    for r,p in zip(rows,predictions):
        src=pool['rows'][r['source_index']];assert src['instruction']==r['instruction'] and src['image_group']==r['image_group']
        b=src['bbox_xyxy']; bh=hit(p['baseline']['final_prediction']['point'],b);vh=hit(p['variant_point'],b)
        bc+=bh;vc+=vh;g+=vh and not bh;l+=bh and not vh
        labels.append(dict(id=r['id'],bbox_xyxy=b,baseline_hit=bh,context_hit=vh))
    n=g+l;pvalue=sum(math.comb(n,k) for k in range(g,n+1))/2**n
    metrics=dict(total=len(rows),baseline_hits=bc,context_hits=vc,gains=g,losses=l,net_gain=g-l,one_sided_exact_p=pvalue,full_coverage=True,infrastructure_exceptions=0,reasons=dict(collections.Counter(p['reason'] for p in predictions)),context_calls=sum(p['context'] is not None for p in predictions),invalid_old_outputs=sum(not parseable(c['output']) for p in predictions for c in p['baseline']['all_predictions']),invalid_context_outputs=sum(p['context'] is not None and not p['context']['parseable'] for p in predictions),prediction_sha256=frozen['sha256'])
    write(split+'_labels_and_scores.json',labels);write(split+'_metrics.json',metrics)
    print(json.dumps(metrics))
if __name__=='__main__':main(sys.argv[1])
