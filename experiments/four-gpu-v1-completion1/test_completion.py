"""Synthetic-only completion provenance, completeness, and scoring regressions."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import merge
import score_completion

COUNTS={'baseline_sealed_part0':111,'baseline_sealed_part1':116,'marginal_coverage_sealed_part0':114,'marginal_coverage_sealed_part1':104}


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def row(index):
    return {'id':'v2-'+str(index),'source_index':index,'source_filename':f'synthetic-{index}.png','img_filename':f'/synthetic/{index}.png','instruction':f'click synthetic {index}','width':10,'height':10}


def record(index,variant,prefix,position,new=False):
    full=[9,9] if index==0 else [1,1]
    final=[9,9] if index==0 and variant=='baseline' else [1,1]
    def candidate(point,stage):
        return {'point':point,'output':'synthetic','region':[0,0,10,10],'coverage':.5,'stage':stage}
    full_candidate=candidate(full,'full');crop=candidate(final,'crop')
    started=(310 if new else 20)+position*.5
    return {'id':'v2-'+str(index),'result':{'all_predictions':[full_candidate,crop],'groups':[[full_candidate],[crop]],'full_image_prediction':full_candidate,'final_prediction':{**crop,'stage':'final'}},
        'started_at':started,'finished_at':started+.25,'calls_cumulative':(position+1)*3,'job_prefix':prefix+('_completion1' if new else '')}


class Fixture:
    def __init__(self,path):
        self.work=path/'work';self.root=path/'root';self.work.mkdir();w=self.work
        self.selection={'dev':[row(i) for i in range(253,445)],'sealed':[row(i) for i in range(253)]}
        source={'source_sha256':{'original.py':'a'*64},'model_revision':'model-v1','dataset_revision':'pro-v1'}
        labels=[{'img_filename':f'synthetic-{i}.png','instruction':f'click synthetic {i}','bbox':[1,1,1,1]} for i in range(253)]
        hashes={}
        for name,items in [('screenspot_desktop_v2.json',labels[:126]),('screenspot_web_v2.json',labels[126:])]:
            p=self.root/'development/screenspot-v2-v1/download'/name;dump(p,items);hashes[name]=merge.sha(p)
        dump(w/'source_contract.json',source);dump(w/'data_source_contract.json',{'revision':'dev-v1','annotation_sha256':hashes});dump(w/'selection.json',self.selection)
        (w/'score.py').write_bytes((Path(__file__).parent/'score.py').read_bytes());(w/'variants.py').write_text('# synthetic fixed variant metadata\n')
        original_names=['selection.json','source_contract.json','data_source_contract.json','score.py','variants.py']
        parent={'implementation_sha256':{name:merge.sha(w/name) for name in original_names},'model_revision':'model-v1','dataset_revision':'pro-v1','development_dataset_revision':'dev-v1','budget_gpu_seconds':3600,'frozen_at_unix':10}
        dump(w/'inputs/preregistration.json',parent);parent_sha=merge.sha(w/'inputs/preregistration.json');dump(w/'inputs/selection.json',self.selection)
        metrics={}
        for v in merge.PARENT_VARIANTS:
            metrics[v]={'net_gain':1 if v=='marginal_coverage' else 0,'variant_hits':183 if v=='marginal_coverage' else 182,'full_hits':182,'losses':0,'model_generate_calls':731,'by_dev_partition':{'old64':{'net_gain':1 if v=='marginal_coverage' else 0},'new128':{'net_gain':0}}}
        dev={'prereg_sha256':parent_sha,'selection_sha256':merge.sha(w/'selection.json'),'variants':metrics}
        dump(w/'inputs/dev_batch_metrics.json',dev)
        decision={'prereg_sha256':parent_sha,'dev_batch_metrics_sha256':merge.sha(w/'inputs/dev_batch_metrics.json'),'selected_variant':'marginal_coverage','eligible_variants':['marginal_coverage'],'dev_gate_passed':True,'timestamp':180}
        dump(w/'inputs/selection_decision.json',decision)
        dump(w/'inputs/worker_result.json',{'status':'budget_exhausted','sealed':None,'pro':'not_run','prereg_sha256':parent_sha,'dev':dev,'finished_at':200})
        self.cached={};self.new={}
        for variant in merge.VARIANTS:
            for part in range(2):
                prefix=f'{variant}_sealed_part{part}';lo=253*part//2;hi=253*(part+1)//2;count=COUNTS[prefix]
                # Deliberately retain distinct whitespace in old and new lines.
                cached=b''.join(('  '+json.dumps(record(i,variant,prefix,j),separators=(',',':'))+'\n').encode() for j,i in enumerate(range(lo,lo+count)))
                suffix=b''.join((json.dumps(record(i,variant,prefix,j,True),indent=None)+' \n').encode() for j,i in enumerate(range(lo+count,hi)))
                (w/'inputs'/(prefix+'_predictions.jsonl')).write_bytes(cached);(w/(prefix+'_new_predictions.jsonl')).write_bytes(suffix)
                self.cached[prefix]=cached;self.new[prefix]=suffix
        inputs=sorted((w/'inputs').iterdir())
        dump(w/'inputs/backup_manifest.json',{'files':[{'path':'development/four-gpu-v1/'+p.name,'sha256':merge.sha(p)} for p in inputs]})
        contract={'winner':'marginal_coverage','parent_preregistration_sha256':parent_sha,'input_sha256':{str(p.relative_to(w)):merge.sha(p) for p in sorted((w/'inputs').iterdir())},
            'prefix_counts':COUNTS,'expected_missing_counts':{prefix:(126 if prefix.endswith('0') else 127)-count for prefix,count in COUNTS.items()},
            'parent_selection_decision_sha256':merge.sha(w/'inputs/selection_decision.json'),'parent_budget_gpu_seconds':3600,'extra_budget_gpu_seconds':600,
            'parent_backup_manifest_sha256':merge.sha(w/'inputs/backup_manifest.json'),'parent_backup_archive_sha256':'b'*64}
        dump(w/'completion_contract.json',contract)
        names=original_names+['completion_contract.json']+list(contract['input_sha256'])
        new_prereg={'implementation_sha256':{name:merge.sha(w/name) for name in names},'model_revision':'model-v1','dataset_revision':'pro-v1','development_dataset_revision':'dev-v1','frozen_at_unix':300}
        dump(w/'preregistration.json',new_prereg);new_sha=merge.sha(w/'preregistration.json')
        for variant in merge.VARIANTS:
            for part in range(2):
                prefix=f'{variant}_sealed_part{part}';count=contract['expected_missing_counts'][prefix]
                dump(w/(prefix+'_new_predictions_frozen.json'),{'sha256':digest(self.new[prefix]),'count':count,'timestamp':500,'prereg_sha256':new_sha,'variant':variant,'phase':'sealed','part':part,'parts':2,
                    'model_generate_calls':count*3,'source_before':source['source_sha256'],'source_after':source['source_sha256'],'first_generate_at':310.1,
                    'parent_cached_sha256':digest(self.cached[prefix]),'reused_count':COUNTS[prefix],'count_scope':'completion-only'})

    def change_new(self,prefix,change):
        path=self.work/(prefix+'_new_predictions.jsonl');records=merge.decode_lines(path.read_bytes());change(records)
        path.write_bytes(b''.join((json.dumps(record)+'\n').encode() for record in records))
        fp=self.work/(prefix+'_new_predictions_frozen.json');freeze=merge.read(fp);freeze['sha256']=merge.sha(path);dump(fp,freeze)


class CompletionTests(unittest.TestCase):
    def fixture(self):
        directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup)
        return Fixture(Path(directory.name))

    def test_parent_guard_and_raw_byte_merge(self):
        f=self.fixture();contract,selection=merge.verify_parent_inputs(f.work,runtime_guard=False)
        self.assertEqual(sum(contract['expected_missing_counts'].values()),61);self.assertEqual(len(selection['sealed']),253)
        result=merge.merge_all(f.work,runtime_guard=False)
        for variant in merge.VARIANTS:
            expected=b''.join(f.cached[f'{variant}_sealed_part{part}']+f.new[f'{variant}_sealed_part{part}'] for part in range(2))
            self.assertEqual((f.work/(variant+'_sealed_predictions.jsonl')).read_bytes(),expected)
            self.assertEqual(result[variant]['count'],253)
            self.assertFalse(result[variant]['model_generate_calls_is_exact'])
        merge.verify_merged(f.work,runtime_guard=False)
        with self.assertRaises(ValueError):merge.merge_all(f.work,runtime_guard=False)

    def test_scoring_both_complete_and_separate_call_provenance(self):
        f=self.fixture();merge.merge_all(f.work,runtime_guard=False)
        result=score_completion.score_completion(f.work,root=f.root,runtime_guard=False)
        base=result['variants']['baseline'];candidate=result['variants']['marginal_coverage']
        self.assertEqual(base['variant_hits'],252);self.assertEqual(candidate['variant_hits'],253)
        self.assertEqual((candidate['gains'],candidate['losses'],candidate['exact_one_sided_p']),(1,0,.5))
        self.assertEqual(candidate['crop_recoveries_when_full_wrong'],1)
        self.assertEqual(base['new_model_generate_calls_exact'],26*3)
        self.assertEqual(candidate['new_model_generate_calls_exact'],35*3)
        self.assertEqual(candidate['legacy_model_generate_calls_lower_bound'],218*3)
        self.assertFalse(candidate['model_generate_calls_is_exact'])
        with patch('score_completion.load_selected_labels',side_effect=AssertionError('labels accessed twice')):
            with self.assertRaises(ValueError):score_completion.score_completion(f.work,root=f.root,runtime_guard=False)

    def test_missing_suffix_freeze_never_reads_labels_or_writes_merge(self):
        f=self.fixture();(f.work/'marginal_coverage_sealed_part1_new_predictions_frozen.json').unlink()
        with self.assertRaises(FileNotFoundError):merge.merge_all(f.work,runtime_guard=False)
        self.assertFalse((f.work/'merge.claim').exists())
        self.assertFalse(list(f.work.glob('*_sealed_predictions.jsonl')))
        with patch('score_completion.load_selected_labels',side_effect=AssertionError('premature labels')):
            with self.assertRaises(FileNotFoundError):score_completion.score_completion(f.work,root=f.root,runtime_guard=False)

    def test_changed_cached_bytes_rejected(self):
        f=self.fixture();p=f.work/'inputs/baseline_sealed_part0_predictions.jsonl';p.write_bytes(p.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):merge.verify_parent_inputs(f.work,runtime_guard=False)

    def test_wrong_suffix_ids_rejected_even_with_matching_sha(self):
        f=self.fixture();f.change_new('baseline_sealed_part0',lambda rows:rows[0].update(id='v2-0'))
        with self.assertRaisesRegex(ValueError,'IDs/count/order'):merge.merge_all(f.work,runtime_guard=False)

    def test_new_prediction_before_new_freeze_rejected(self):
        f=self.fixture();f.change_new('baseline_sealed_part0',lambda rows:rows[0].update(started_at=299))
        with self.assertRaisesRegex(ValueError,'time/job'):merge.merge_all(f.work,runtime_guard=False)

    def test_rewritten_merged_whitespace_rejected_before_labels(self):
        f=self.fixture();merge.merge_all(f.work,runtime_guard=False)
        p=f.work/'baseline_sealed_predictions.jsonl';p.write_bytes(p.read_bytes().lstrip())
        with patch('score_completion.load_selected_labels',side_effect=AssertionError('premature labels')):
            with self.assertRaisesRegex(ValueError,'Merged bytes'):score_completion.score_completion(f.work,root=f.root,runtime_guard=False)

    def test_changed_new_freeze_provenance_rejected(self):
        f=self.fixture();p=f.work/'baseline_sealed_part0_new_predictions_frozen.json';obj=merge.read(p);obj['parent_cached_sha256']='0'*64;dump(p,obj)
        with self.assertRaisesRegex(ValueError,'cached-prefix provenance'):merge.merge_all(f.work,runtime_guard=False)


if __name__=='__main__':unittest.main()
