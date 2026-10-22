"""Synthetic-only data/batch scoring tests; no project labels or models accessed."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import data
import score


def candidate(point, stage):
    return dict(point=list(point),output='(10,20)',region=[0,0,100,100],coverage=0,stage=stage)


def prediction(index, final=(10,20), full=(0,0), calls=4, job='synthetic'):
    candidates = [candidate(full,'full_image'),candidate(final,'subimage_1'),candidate((0,0),'subimage_2')]
    result = dict(all_predictions=candidates,groups=[candidates],full_image_prediction=candidates[0],final_prediction=candidates[1])
    return dict(id='v2-'+str(index),result=result,started_at=1.0,finished_at=2.0,calls_cumulative=calls,job_prefix=job)


def metadata_fixture():
    pool_rows=[];images=[];clusters=[];canonical=[]
    for i in range(445):
        rgb=format(i+1,'064x');filename='synthetic-'+str(i)+'.png';local='/synthetic/images/'+filename
        row=dict(id='v2-'+str(i),source_index=i,img_filename=filename,instruction='synthetic '+str(i),data_type='icon',data_source='synthetic',platform='desktop' if i<223 else 'web',image_group=rgb,eligible=True)
        image=dict(filename=filename,local_path=local,encoded_sha256=format(i+1000,'064x'),width=100,height=100,rgb_sha256=rgb,dhash64=format(i,'016x'),eligible=True)
        cluster_id='cluster-'+str(i)
        pool_rows.append(row);images.append(image);clusters.append(dict(cluster_id=cluster_id,unique_rgb_sha256=[rgb],filenames=[filename]))
        canonical.append(dict(id=row['id'],source_index=i,source_filename=filename,img_filename=local,width=100,height=100,encoded_sha256=image['encoded_sha256'],rgb_sha256=rgb,cluster_id=cluster_id,instruction=row['instruction'],platform=row['platform'],ui_type='icon'))
    old={'dev':[{**{k:v for k,v in row.items() if k not in {'source_filename','rgb_sha256','cluster_id'}},'image_group':row['rgb_sha256']} for row in canonical[:64]],'holdout':[]}
    vote={'screen':canonical[64:192],'sealed':canonical[192:]}
    return pool_rows,images,old,vote,{'clusters':clusters}


class FourGPUScoreTests(unittest.TestCase):
    def test_data_unifies_192_and_preserves_253_without_labels(self):
        inputs=metadata_fixture();selection=data.build_selection(*inputs)
        self.assertEqual([r['id'] for r in selection['dev']],['v2-'+str(i) for i in range(192)])
        self.assertEqual(selection['sealed'],inputs[3]['sealed'])
        self.assertTrue(all(set(r)==set(data.ROW_FIELDS) for group in selection.values() for r in group))
        changed=copy.deepcopy(inputs);changed[2]['dev'][0]['instruction']='changed'
        with self.assertRaises(ValueError): data.build_selection(*changed)
        changed=copy.deepcopy(inputs);changed[0][0]['bbox']=[0,0,1,1]
        with self.assertRaises(ValueError): data.build_selection(*changed)
        changed=copy.deepcopy(inputs);changed[4]['clusters'][1]['unique_rgb_sha256']=[changed[4]['clusters'][0]['unique_rgb_sha256'][0]]
        with self.assertRaises(ValueError): data.build_selection(*changed)

    def test_paired_metrics_oracle_and_inclusive_edges(self):
        rows=data.build_selection(*metadata_fixture())['dev'][:4]
        labels={r['id']:dict(img_filename=r['source_filename'],instruction=r['instruction'],bbox=[10,20,10,10]) for r in rows}
        baseline=[prediction(0,(0,0),(0,0)),prediction(1,(20,30),(20,30)),prediction(2,(0,0),(20,30)),prediction(3,(10,20),(10,20))]
        variant=[prediction(0,(10,20),(0,0)),prediction(1,(0,0),(20,30)),prediction(2,(20,30),(20,30)),prediction(3,(10,20),(10,20))]
        metrics,audit=score.score_records(rows,variant,labels,baseline)
        self.assertEqual((metrics['baseline_hits'],metrics['variant_hits'],metrics['full_hits']),(2,3,3))
        self.assertEqual((metrics['gains'],metrics['losses'],metrics['exact_one_sided_p']),(2,1,0.5))
        self.assertEqual((metrics['candidate_oracle_hits'],metrics['baseline_candidate_oracle_hits']),(4,3))
        self.assertEqual(metrics['full_point_adoption_count'],2)
        self.assertEqual(metrics['crop_recoveries_when_full_wrong'],1)
        self.assertEqual(audit[1]['bbox_xyxy'],[10,20,20,30])
        self.assertEqual(score.exact_one_sided_p(0,0),1)

    def test_changed_full_output_cannot_satisfy_crop_rescue(self):
        row=data.build_selection(*metadata_fixture())['dev'][0]
        label={row['id']:dict(img_filename=row['source_filename'],instruction=row['instruction'],bbox=[10,20,10,10])}
        base=prediction(0,(0,0),(0,0));variant=prediction(0,(10,20),(10,20))
        metrics,_=score.score_records([row],[variant],label,[base])
        self.assertEqual(metrics['gains_vs_full'],1)
        self.assertEqual(metrics['full_point_difference_count'],1)
        self.assertEqual(metrics['crop_recoveries_when_full_wrong'],0)

    def make_batch_fixture(self, root):
        work=root/'work';work.mkdir()
        inputs=metadata_fixture()
        for name,value in zip(data.INPUT_NAMES,inputs):(work/name).write_text(json.dumps(value))
        selection=data.prepare(work)
        download=root/'development/screenspot-v2-v1/download';download.mkdir(parents=True)
        source_rows=[dict(img_filename=r['img_filename'],instruction=r['instruction'],bbox=[10,20,10,10]) for r in inputs[0]]
        (download/'screenspot_desktop_v2.json').write_text(json.dumps(source_rows[:223]))
        (download/'screenspot_web_v2.json').write_text(json.dumps(source_rows[223:]))
        source_contract=dict(repo='synthetic',revision='synthetic-revision',annotation_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in download.iterdir()})
        (work/'data_source_contract.json').write_text(json.dumps(source_contract))
        prereg=dict(frozen_at_unix=0.0,development_dataset_revision='synthetic-revision',implementation_sha256={name:score.digest((work/name).read_bytes()) for name in ('selection.json','data_source_contract.json')})
        (work/'preregistration.json').write_text(json.dumps(prereg));prereg_sha=score.digest((work/'preregistration.json').read_bytes())
        for variant in score.VARIANTS:
            self.write_predictions(work,'dev',variant,selection['dev'],prereg_sha)
        return work,selection,prereg_sha,source_contract

    def write_predictions(self,work,phase,variant,rows,prereg_sha,shards=False):
        records=[];counters={}
        for number,row in enumerate(rows):
            job=variant+'-'+str(number%2 if shards else 0);counters[job]=counters.get(job,0)+4
            item=prediction(row['source_index'],calls=counters[job],job=job)
            if shards:
                item['started_at']=float(number+1+(5000 if number%2 else 0));item['finished_at']=item['started_at']+0.5
            records.append(item)
        payload=''.join(json.dumps(p)+'\n' for p in records).encode();prefix=variant+'_'+phase+'_predictions'
        (work/(prefix+'.jsonl')).write_bytes(payload)
        (work/(prefix+'_frozen.json')).write_text(json.dumps(dict(sha256=score.digest(payload),count=len(records),timestamp=time.time()-1,prereg_sha256=prereg_sha)))

    def test_all_dev_variants_are_scored_together_with_partitions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);work,_,_,_=self.make_batch_fixture(root)
            capture=io.StringIO()
            with contextlib.redirect_stdout(capture): batch=score.score_frozen_batch(work,'dev',list(score.VARIANTS),root=root,runtime_guard=False)
            self.assertEqual(capture.getvalue(),'')
            self.assertEqual(set(batch['variants']),set(score.VARIANTS))
            for metrics in batch['variants'].values():
                self.assertEqual(metrics['variant_hits'],192)
                self.assertEqual(metrics['model_generate_calls'],768)
                self.assertEqual(metrics['by_dev_partition']['old64']['total'],64)
                self.assertEqual(metrics['by_dev_partition']['new128']['total'],128)
            saved=json.loads((work/'dev_labels_and_scores.json').read_text())
            self.assertEqual(len(saved['ids']),192)
            self.assertFalse((work/'sealed_labels_and_scores.json').exists())

    def test_incomplete_dev_or_bad_freeze_blocks_all_label_access(self):
        for issue in ('missing_variant','bad_hash','missing_time'):
            with self.subTest(issue=issue),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);work,selection,prereg_sha,_=self.make_batch_fixture(root)
                prefix='mean_head_dev_predictions'
                if issue=='missing_variant':(work/(prefix+'.jsonl')).unlink()
                elif issue=='bad_hash':
                    freeze=json.loads((work/(prefix+'_frozen.json')).read_text());freeze['sha256']='0'*64
                    (work/(prefix+'_frozen.json')).write_text(json.dumps(freeze))
                else:
                    path=work/(prefix+'.jsonl');records=[json.loads(s) for s in path.read_text().splitlines()];del records[0]['started_at']
                    payload=''.join(json.dumps(p)+'\n' for p in records).encode();path.write_bytes(payload)
                    freeze=json.loads((work/(prefix+'_frozen.json')).read_text());freeze['sha256']=score.digest(payload)
                    (work/(prefix+'_frozen.json')).write_text(json.dumps(freeze))
                with patch.object(score,'load_selected_labels',side_effect=AssertionError('Premature label access')) as labels:
                    with self.assertRaises((ValueError,FileNotFoundError)):score.score_frozen_batch(work,'dev',list(score.VARIANTS),root=root,runtime_guard=False)
                    labels.assert_not_called()
                self.assertFalse((work/'dev_batch_metrics.json').exists())

    def test_sealed_only_selected_winner_and_nonmonotonic_shard_times(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);work,selection,prereg_sha,_=self.make_batch_fixture(root)
            score.score_frozen_batch(work,'dev',list(score.VARIANTS),root=root,runtime_guard=False)
            decision=dict(dev_gate_passed=True,selected_variant='half_crop',prereg_sha256=prereg_sha,dev_batch_metrics_sha256=score.digest((work/'dev_batch_metrics.json').read_bytes()))
            (work/'selection_decision.json').write_text(json.dumps(decision))
            for variant in ('baseline','half_crop'):self.write_predictions(work,'sealed',variant,selection['sealed'],prereg_sha,shards=True)
            with patch.object(score,'load_selected_labels',side_effect=AssertionError('Unauthorized sealed label access')) as labels:
                with self.assertRaises(ValueError):score.score_frozen_batch(work,'sealed',['baseline','mean_head'],root=root,runtime_guard=False)
                labels.assert_not_called()
            batch=score.score_frozen_batch(work,'sealed',['baseline','half_crop'],root=root,runtime_guard=False)
            self.assertEqual(set(batch['variants']),{'baseline','half_crop'})
            self.assertEqual(batch['variants']['half_crop']['model_generate_calls'],253*4)
            self.assertEqual(len(batch['variants']['half_crop']['generate_calls_by_job']),2)
            saved=json.loads((work/'sealed_labels_and_scores.json').read_text())
            self.assertEqual(set(saved['ids']),{r['id'] for r in selection['sealed']})

    def test_annotation_hash_rejected_before_parsing_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);work,_,_,contract=self.make_batch_fixture(root)
            (root/'development/screenspot-v2-v1/download/screenspot_web_v2.json').write_text('changed bytes')
            with patch.object(score.json,'loads',side_effect=AssertionError('Parsed labels before hash validation')) as parse:
                with self.assertRaisesRegex(ValueError,'annotation hash mismatch'):score.load_selected_labels(root,['v2-0'],contract['annotation_sha256'])
                parse.assert_not_called()


if __name__=='__main__':unittest.main()
