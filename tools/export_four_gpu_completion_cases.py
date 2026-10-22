#!/usr/bin/env python3
"""Export only independently verified, complete 253-case confirmation evidence.

Creates a separate publication staging tree. Never loads a model, reads raw Pro
annotations, changes experiment evidence, or writes to the public repository.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
EXPECTED_PREREG = 'a54c64dd32057f845266abcd67c4d80cca1f245a6e1345501091ec62d9c1bfe3'
PARENT_PREREG = 'fa93ddfc7224c80ebdc4e261e6a2d1d1733dbd4e91429affca582b5e8778e703'
VARIANTS = ('baseline', 'marginal_coverage')
CATEGORIES = ('improved','regressed','changed_both_correct','changed_both_wrong')


def require(condition,message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()


class Evidence:
    def __init__(self):
        self.hashes={}

    def bytes(self,path,name,expected=None):
        value=Path(path).read_bytes();actual=digest(value)
        require(expected is None or actual==expected,'Evidence hash mismatch: '+name)
        require(name not in self.hashes or self.hashes[name]==actual,'Evidence changed during export')
        self.hashes[name]=actual
        return value

    def json(self,path,name,expected=None):
        return json.loads(self.bytes(path,name,expected))


def records(payload):
    require(payload.endswith(b'\n'),'Incomplete prediction journal')
    lines=payload.splitlines(keepends=True)
    require(all(line.strip() for line in lines),'Empty prediction row')
    return [json.loads(line) for line in lines],lines


def inside(point,box):
    require(len(point)==2 and all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in point),'Invalid candidate point')
    require(len(box)==4 and all(math.isfinite(x) for x in box) and box[0]<=box[2] and box[1]<=box[3],'Invalid audited box')
    return box[0]<=point[0]<=box[2] and box[1]<=point[1]<=box[3]


def case_record(row,baseline,candidate,saved,base_line,variant_line):
    bp=baseline['result']['final_prediction']['point'];vp=candidate['result']['final_prediction']['point'];box=saved['bbox_xyxy']
    bp=list(bp);vp=list(vp);bh=inside(bp,box);vh=inside(vp,box)
    require(bh==saved['baseline_hit'] and vh==saved['variant_hit'],'Audited saved hit flags differ')
    full=baseline['result']['full_image_prediction']['point'];own=candidate['result']['full_image_prediction']['point']
    require(inside(full,box)==saved['full_hit'] and inside(own,box)==saved['variant_full_hit'],'Audited full controls differ')
    moved=bp!=vp
    category=('improved' if vh else 'regressed') if bh!=vh else ('changed_both_correct' if vh else 'changed_both_wrong') if moved else 'unchanged'
    return {'experiment':'four-gpu-v1-completion1','method':'marginal_coverage','dataset':'ScreenSpot-v2','split':'sealed253',
        'case_id':row['id'],'source_index':row['source_index'],'instruction':row['instruction'],'image_filename':row['source_filename'],
        'baseline_point':bp,'variant_point':vp,'baseline_correct':bh,'variant_correct':vh,'coordinate_changed':moved,'change_category':category,
        'coordinate_delta':[vp[i]-bp[i] for i in (0,1)],'euclidean_displacement':math.dist(bp,vp),'bbox_xyxy':box,
        'common_full_point':full,'variant_own_full_point':own,'common_full_correct':saved['full_hit'],'variant_own_full_correct':saved['variant_full_hit'],
        'image_encoded_sha256':row.get('encoded_sha256'),'baseline_prediction_line_sha256':digest(base_line),'variant_prediction_line_sha256':digest(variant_line),
        'baseline_record_origin':'completion_suffix' if baseline['job_prefix'].endswith('_completion1') else 'original_cached_prefix',
        'variant_record_origin':'completion_suffix' if candidate['job_prefix'].endswith('_completion1') else 'original_cached_prefix'}


def csv_bytes(changes):
    fields=['case_id','dataset','split','source_index','instruction','image_filename','baseline_x','baseline_y','variant_x','variant_y','baseline_correct','variant_correct','change_category',
        'bbox_x1','bbox_y1','bbox_x2','bbox_y2','delta_x','delta_y','euclidean_displacement','baseline_record_origin','variant_record_origin','image_encoded_sha256','baseline_prediction_line_sha256','variant_prediction_line_sha256']
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader()
    for row in changes:
        flat={key:row.get(key) for key in fields}
        for prefix,values,axes in [('baseline',row['baseline_point'],('x','y')),('variant',row['variant_point'],('x','y')),('bbox',row['bbox_xyxy'],('x1','y1','x2','y2')),('delta',row['coordinate_delta'],('x','y'))]:
            flat.update({prefix+'_'+axis:value for axis,value in zip(axes,values)})
        writer.writerow(flat)
    return stream.getvalue().encode()


def safe_md(value):
    return str(value).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;').replace('|','\\|').replace('\n',' ')


def documentation(summary,changes):
    metrics=summary['metrics'];n=summary['total'];categories=summary['change_categories'];decision=summary['confirmation_gate_passed']
    conclusion=('完整 sealed253 通过原先固定的确认门槛。此结果只允许后续另行冻结和核验 Pro 实现；本次补全没有运行 Pro。' if decision else '完整 sealed253 未通过原先固定的确认门槛；本次没有运行 Pro，也不据此更换候选或重新选择参数。')
    text=f'''# 四卡实验：同一候选的独立确认补全

这是 `four-gpu-v1` 的有界补全 `four-gpu-v1-completion1`。原运行仍保留为 **budget_exhausted**：在最初 3600 GPU-seconds 预算下，baseline 完成 227/253、`marginal_coverage` 完成 218/253，未生成完整 sealed 冻结或准确率。用户随后明确批准额外 **600 GPU-seconds**，用于完成缺少的 61 条预测；原预算中止没有被覆盖或追溯视为在原预算内完成。

算法、权重、数据划分、候选选择和确认门槛保持不变。开发集四组已经固定选择唯一候选 `marginal_coverage`，补全期间没有重新选择候选。原 **445 条预测逐字节复用**，只新增 **61 条后缀预测**；最终两组各 253 条按原顺序完整冻结后才评分。模型仍为 Qwen3-VL-8B-Instruct，没有训练、微调或更换模型。

## 完整确认结果

| 范围 | baseline | marginal_coverage | 净变化 | 改善 / 退步 | 单侧精确配对 p |
|---|---:|---:|---:|---:|---:|
| ScreenSpot-v2 sealed253 | {metrics['baseline_hits']}/{n} ({100*metrics['baseline_accuracy']:.4f}%) | {metrics['variant_hits']}/{n} ({100*metrics['variant_accuracy']:.4f}%) | {metrics['net_gain']:+d} ({100*metrics['net_gain']/n:+.4f} pp) | {metrics['gains']} / {metrics['losses']} | {metrics['exact_one_sided_p']:.8g} |

共同 full-image control 为 **{metrics['full_hits']}/{n}**，本候选自己的 full-image 输出为 **{metrics['variant_full_hits']}/{n}**；两组 full 点不同的样本数为 **{metrics['full_point_difference_count']}**。同时满足“candidate 正确、共同 full 错、候选自己的 full 也错”的 crop recovery 为 **{metrics['crop_recoveries_when_full_wrong']}**。

原固定门槛为：candidate 相对共同 baseline 净增大于 0；253 条 sealed 单独计算的单侧精确配对 p≤0.05；candidate 命中数不少于共同 full；上述 crop recovery 至少 1 例。开发集不并入确认 p 值。**门槛通过：{str(decision).lower()}。** {conclusion}

这不是 ScreenSpot-Pro 分数。已有独立核验的 Pro 最佳结果仍为 **1025/1581 = 64.8324%**，论文 65.3% 的精确复现问题保持原先说明。

## 全部坐标变化案例

共 **{summary['coordinate_changed']}** 条最终坐标变化：改善 {categories['improved']}、退步 {categories['regressed']}、两者都对但坐标变动 {categories['changed_both_correct']}、两者都错但坐标变动 {categories['changed_both_wrong']}。数值坐标直接比较，不先四舍五入。完整改变案例保存于 [JSON](../results/four_gpu_completion_case_changes.json) 与 [CSV](../results/four_gpu_completion_case_changes.csv)；未变化样本的数量和命中情况保留在 [summary](../results/four_gpu_completion_summary.json)。

| case ID | instruction | baseline → candidate | 类别 |
|---|---|---|---|
'''
    for row in changes:
        text+=f"| {safe_md(row['case_id'])} | {safe_md(row['instruction'])} | {safe_md(row['baseline_point'])} → {safe_md(row['variant_point'])} | {safe_md(row['change_category'])} |\n"
    text+=f'''
## 预算、冻结与核验范围

- 原运行记录 GPU-seconds：{summary['resources']['parent_recorded_gpu_seconds']:.6f}；本次额外记录 GPU-seconds：{summary['resources']['completion_recorded_gpu_seconds']:.6f}，额外上限为 600。GPU-seconds 是各模型 worker 生命周期之和，不是 GPU 利用率积分。
- 旧中断 worker 已完成记录中的 generate 计数只是下界，因为中断时未落盘的调用可能不在计数内；新增后缀的冻结计数是精确计数。两类计数在 summary 中分别保存，合计仍标为下界。
- 父预注册 SHA256：`{summary['provenance']['parent_preregistration_sha256']}`。
- 补全预注册 SHA256：`{summary['provenance']['preregistration_sha256']}`。
- 原方法 `variants.py` SHA256：`{summary['provenance']['variants_py_sha256']}`；原评分函数 `score.py` SHA256：`{summary['provenance']['score_py_sha256']}`。
- 独立结果审核 SHA256：`{summary['provenance']['independent_result_audit_sha256']}`。
- 独立执行审核 SHA256：`{summary['provenance']['independent_execution_audit_sha256']}`，共 {summary['independent_execution_audit']['check_count']} 项检查通过；完整证据文件和发布文件哈希见 [publication manifest](../results/four_gpu_completion_publication_manifest.json)。

独立数值审核与独立执行审核均已通过；审核通过表示完整性、记录一致性及执行边界获得核验，不改变上文算法确认门槛的结果。

独立结果核验器先验证 445 条缓存与父备份逐字节相同、61 条新后缀及两组合并冻结，再从固定版本 ScreenSpot-v2 原始 desktop/web 标注恢复 ID，独立重算完整 253 条的 inclusive bbox 命中、所有配对指标及固定门槛。本导出工具只读取已通过审核的完整结果与保存的标签，不运行模型、重选方法或读取原始 Pro 标注。

记录的源码/模型观察和时间戳不构成持续运行时或 OS 文件访问证明；claim 与不可覆盖的产物也不能证明完全不存在未记录的行为。模型权重张量和全部图像像素没有在本导出步骤重新核验。独立执行审核另行核对进程归属、额外预算及终态无活动实验进程；设备级 telemetry 可能包含其他进程，不等于实验 worker 独占利用率。原预算中止阶段没有计算部分 sealed 准确率，补全结果不应被解释为原先部分结果已经通过确认。
'''
    text+='\n复核导出：\n\n```bash\npython tools/export_four_gpu_completion_cases.py --audit <verified-result-audit.json> --execution-audit <verified-execution-audit.json> --backup <completion-backup> --parent-backup <original-backup> --output-dir <staging-dir>\npython tools/export_four_gpu_completion_cases.py --audit <verified-result-audit.json> --execution-audit <verified-execution-audit.json> --backup <completion-backup> --parent-backup <original-backup> --output-dir <staging-dir> --verify-only\n```\n'
    return text.encode()


def build(audit_path,backup,parent_backup,expected_prereg=EXPECTED_PREREG,execution_audit_path=None):
    evidence=Evidence();audit=evidence.json(audit_path,'audit/independent_completion_result.json')
    # This guard is before any completed prediction or label artifact is read.
    require(audit.get('passed') is True and audit.get('status')=='complete_independently_verified' and audit.get('accuracy_computed') is True and audit.get('count')==253,'Independent complete result audit is required')
    require(audit.get('cached_record_count')==445 and audit.get('new_record_count')==61 and audit.get('preregistration_sha256')==expected_prereg and audit.get('parent_preregistration_sha256')==PARENT_PREREG,'Independent audit scope/identity differs')
    require(audit.get('confirmation',{}).get('winner')=='marginal_coverage' and audit.get('terminal_status') in ('completed_confirmation_gate_failed','needs_pro_review'),'Incomplete or unexpected audited terminal result')
    require(execution_audit_path is not None,'Independent execution audit is required')
    execution=evidence.json(execution_audit_path,'audit/completion_execution.json')
    require(execution.get('passed') is True and execution.get('issues')==[] and execution.get('checks') and all(check.get('passed') is True for check in execution['checks']),'Independent execution audit has not passed')
    require(execution.get('expected_preregistration_sha256')==expected_prereg and execution['metrics']['backup_evidence']['manifest_sha256']==audit['backup_manifest_sha256'],'Execution/result audits bind different evidence')
    require(execution['metrics']['execution_outcome']==audit['terminal_status'] and execution['metrics']['backup_evidence']['active_experiment_processes']==[],'Execution outcome/process observation differs')
    require(execution['resources']['cached_rows']==445 and execution['resources']['new_completed_rows']==61 and execution['resources']['extra_budget_gpu_seconds']==600 and execution['resources']['extra_gpu_seconds']<=600,'Execution audit completion/budget scope differs')
    work=Path(backup)/'development/four-gpu-v1-completion1';parent=Path(parent_backup)/'development/four-gpu-v1'
    prereg=evidence.json(work/'preregistration.json','completion/preregistration.json',expected_prereg)
    contract=evidence.json(work/'completion_contract.json','completion/completion_contract.json',audit['completion_contract_sha256'])
    require(contract['winner']=='marginal_coverage' and contract['extra_budget_gpu_seconds']==600,'Completion authorization scope differs')
    require(prereg['implementation_sha256']==audit['implementation_sha256'],'Audited frozen implementation identity differs')
    for name,expected in prereg['implementation_sha256'].items():
        require(not Path(name).is_absolute() and '..' not in Path(name).parts,'Unsafe frozen source/input path')
        evidence.bytes(work/name,'completion/'+name,expected)
    parent_worker=evidence.json(parent/'worker_result.json','parent/worker_result.json',contract['input_sha256']['inputs/worker_result.json'])
    require(parent_worker['status']=='budget_exhausted' and parent_worker['sealed'] is None and parent_worker['pro']=='not_run','Original budget-stop outcome differs')
    terminal=evidence.json(work/'worker_result.json','completion/worker_result.json')
    batch=evidence.json(work/'sealed_batch_metrics.json','completion/sealed_batch_metrics.json',audit['sealed_batch_metrics_sha256'])
    require(terminal['sealed']==batch and terminal['status']==audit['terminal_status'] and terminal['pro']=='not_run','Terminal batch/scope differs')
    require(terminal['extra_gpu_seconds']==execution['resources']['extra_gpu_seconds'] and parent_worker['gpu_seconds']==execution['resources']['unchanged_parent_gpu_seconds'],'Execution resource counts differ from terminal evidence')
    selection=evidence.json(work/'selection.json','completion/selection.json',batch['selection_sha256'])['sealed']
    require(len(selection)==253 and len({r['id'] for r in selection})==253,'Complete unique selection required')
    predictions={};lines={};freeze_map={}
    for variant in VARIANTS:
        name=variant+'_sealed_predictions';artifacts=audit['prediction_artifacts'][variant]
        raw=evidence.bytes(work/(name+'.jsonl'),'completion/'+name+'.jsonl',artifacts['predictions_sha256'])
        frozen=evidence.json(work/(name+'_frozen.json'),'completion/'+name+'_frozen.json',artifacts['freeze_sha256'])
        require(frozen['sha256']==digest(raw) and frozen['count']==253 and frozen['prereg_sha256']==expected_prereg,'Incomplete prediction freeze')
        expected_raw=b''
        for provenance in frozen['provenance']:
            cached=evidence.bytes(work/provenance['cached_path'],'completion/'+provenance['cached_path'],provenance['cached_sha256'])
            original=evidence.bytes(parent/Path(provenance['cached_path']).name,'parent/'+Path(provenance['cached_path']).name,provenance['cached_sha256'])
            require(cached==original,'Cached prediction bytes differ from original parent')
            suffix=evidence.bytes(work/provenance['new_path'],'completion/'+provenance['new_path'],provenance['new_sha256'])
            require(len(records(cached)[0])==provenance['cached_count'] and len(records(suffix)[0])==provenance['new_count'],'Prefix/suffix counts differ')
            expected_raw+=cached+suffix
        require(expected_raw==raw,'Combined predictions do not preserve prefix/suffix bytes')
        predictions[variant],lines[variant]=records(raw);freeze_map[variant]=frozen
        require([r['id'] for r in predictions[variant]]==[r['id'] for r in selection],'Complete ordered prediction IDs required')
    # Both full results and their independently audited hashes have now passed.
    labels=evidence.json(work/'sealed_labels_and_scores.json','completion/sealed_labels_and_scores.json',audit['sealed_labels_and_scores_sha256'])
    require(labels['phase']=='sealed' and labels['ids']==[r['id'] for r in selection] and set(labels['variants'])==set(VARIANTS),'Complete saved label scope differs')
    saved=labels['variants']['marginal_coverage'];require(len(saved)==253,'Saved label count differs')
    cases=[]
    for row,base,candidate,score,bl,vl in zip(selection,predictions['baseline'],predictions['marginal_coverage'],saved,lines['baseline'],lines['marginal_coverage']):
        require(score['id']==row['id'] and score['source_index']==row['source_index'] and score['source_filename']==row['source_filename'],'Saved label identity differs')
        cases.append(case_record(row,base,candidate,score,bl,vl))
    counts=Counter(row['change_category'] for row in cases);changes=[r for r in cases if r['coordinate_changed']]
    metrics=audit['variants']['marginal_coverage']
    require(sum(r['baseline_correct'] for r in cases)==metrics['baseline_hits'] and sum(r['variant_correct'] for r in cases)==metrics['variant_hits'],'Exported full-set scores differ')
    require(counts['improved']==metrics['gains'] and counts['regressed']==metrics['losses'],'Exported paired counts differ')
    audited_cases=[{'id':r['case_id'],'category':r['change_category'],'coordinate_changed':r['coordinate_changed'],'baseline_correct':r['baseline_correct'],'variant_correct':r['variant_correct']} for r in changes]
    require(audited_cases==audit['paired_case_changes'],'Coordinate-change case list differs from independent audit')
    for variant in VARIANTS:
        reported={k:v for k,v in batch['variants'][variant].items() if k not in ('comparison_control','metric_definitions','call_accounting_note')}
        require(reported==audit['variants'][variant],'Published metrics differ from independently verified metrics')
    summary={'schema_version':1,'experiment':'four-gpu-v1-completion1','method':'marginal_coverage','dataset':'ScreenSpot-v2','split':'sealed253','total':253,
        'model':'Qwen3-VL-8B-Instruct','model_revision':prereg['model_revision'],'dataset_revision':prereg['development_dataset_revision'],
        'model_weights_changed':False,'method_changed_from_parent':False,'selection_rule_changed':False,'confirmation_gate_changed':False,
        'original_outcome':'budget_exhausted','completion_outcome':terminal['status'],'confirmation_gate_passed':audit['confirmation']['passed'],
        'cached_record_count':445,'new_record_count':61,'baseline_total':253,'candidate_total':253,'metrics':metrics,
        'coordinate_changed':len(changes),'coordinates_unchanged':253-len(changes),'change_categories':{k:counts[k] for k in CATEGORIES},
        'unchanged_both_correct':sum(not r['coordinate_changed'] and r['baseline_correct'] for r in cases),'unchanged_both_wrong':sum(not r['coordinate_changed'] and not r['baseline_correct'] for r in cases),
        'resources':{'parent_budget_gpu_seconds':3600,'parent_recorded_gpu_seconds':parent_worker['gpu_seconds'],'extra_authorized_budget_gpu_seconds':600,'completion_recorded_gpu_seconds':terminal['extra_gpu_seconds'],
            'call_counts':{v:{k:freeze_map[v][k] for k in ('legacy_model_generate_calls_lower_bound','new_model_generate_calls_exact','model_generate_calls_lower_bound','model_generate_calls_is_exact')} for v in VARIANTS}},
        'provenance':{'parent_preregistration_sha256':PARENT_PREREG,'preregistration_sha256':expected_prereg,'completion_contract_sha256':audit['completion_contract_sha256'],
            'variants_py_sha256':prereg['implementation_sha256']['variants.py'],'score_py_sha256':prereg['implementation_sha256']['score.py'],'implementation_sha256':prereg['implementation_sha256'],
            'independent_result_audit_sha256':evidence.hashes['audit/independent_completion_result.json'],'independent_result_verifier_sha256':audit['verifier_sha256'],
            'independent_execution_audit_sha256':evidence.hashes['audit/completion_execution.json'],'independent_execution_verifier_sha256':execution['audit_script_sha256']},
        'independent_execution_audit':{'passed':True,'check_count':len(execution['checks']),'scope':execution['audit_scope'],'limitations':execution['limitations']},
        'execution_audited_resources':execution['resources'],
        'independent_audit_limits':audit['limitations'],'export_scope':'Retrospective mechanical reporting only; no model execution, new method selection, or Pro data access.',
        'not_evaluated':['ScreenSpot-Pro for this method'],'best_verified_pro':{'correct':1025,'total':1581,'accuracy_percent':100*1025/1581}}
    files={'results/four_gpu_completion_summary.json':json_bytes(summary),'results/four_gpu_completion_case_changes.json':json_bytes(changes),
        'results/four_gpu_completion_case_changes.csv':csv_bytes(changes),'docs/FOUR_GPU_COMPLETION.md':documentation(summary,changes),
        'tools/export_four_gpu_completion_cases.py':Path(__file__).read_bytes()}
    manifest={'schema_version':1,'complete_verified_confirmation_only':True,'count':253,'input_sha256':evidence.hashes,'output_sha256':{name:digest(value) for name,value in files.items()},'contains_images':False,'contains_original_raw_annotations':False}
    files['results/four_gpu_completion_publication_manifest.json']=json_bytes(manifest)
    return files,summary


def self_test():
    row={'id':'v2-0','source_index':0,'source_filename':'synthetic.png','instruction':'synthetic','encoded_sha256':'a'*64}
    def prediction(final,full,prefix):
        return {'result':{'final_prediction':{'point':final},'full_image_prediction':{'point':full}},'job_prefix':prefix}
    base=prediction([0,0],[0,0],'baseline_sealed_part0');variant=prediction([2,2],[0,0],'marginal_coverage_sealed_part0_completion1')
    saved={'bbox_xyxy':[1,1,2,2],'baseline_hit':False,'variant_hit':True,'full_hit':False,'variant_full_hit':False}
    case=case_record(row,base,variant,saved,b'old\n',b'new\n')
    require(case['change_category']=='improved' and case['baseline_record_origin']=='original_cached_prefix' and case['variant_record_origin']=='completion_suffix','Synthetic case/provenance mismatch')
    require('baseline_x' in csv_bytes([case]).decode(),'Synthetic CSV schema missing')
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        directory=Path(directory);audit=directory/'incomplete.json';audit.write_bytes(json_bytes({'passed':False,'count':253}))
        try:build(audit,directory/'does-not-exist',directory/'does-not-exist')
        except ValueError as error:require('Independent complete result audit' in str(error),'Incomplete report did not fail before artifact reads')
        else:raise AssertionError('Incomplete result exported')
    print(json.dumps({'synthetic_self_test':'passed','real_labels_accessed':False}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path);parser.add_argument('--execution-audit',type=Path);parser.add_argument('--backup',type=Path);parser.add_argument('--parent-backup',type=Path)
    parser.add_argument('--output-dir',type=Path,default=PROJECT/'four_gpu_completion_publication_staging')
    parser.add_argument('--expected-prereg-sha256',default=EXPECTED_PREREG);parser.add_argument('--verify-only',action='store_true');parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test();return
    if any(value is None for value in (args.audit,args.execution_audit,args.backup,args.parent_backup)):parser.error('--audit, --execution-audit, --backup and --parent-backup are required')
    files,summary=build(args.audit,args.backup,args.parent_backup,args.expected_prereg_sha256,args.execution_audit)
    if args.verify_only:
        require(all((args.output_dir/name).read_bytes()==value for name,value in files.items()),'Staging files differ from verified export')
    else:
        require(not args.output_dir.exists(),'Output directory already exists; refuse overwrite')
        for name,value in files.items():
            path=args.output_dir/name;path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as stream:stream.write(value)
    print(json.dumps({'status':'verified' if args.verify_only else 'staged','count':summary['total'],'coordinate_changed':summary['coordinate_changed'],'change_categories':summary['change_categories'],'confirmation_gate_passed':summary['confirmation_gate_passed'],'output_dir':str(args.output_dir)},ensure_ascii=False))


if __name__=='__main__':main()
