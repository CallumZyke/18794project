#!/usr/bin/env python3
"""Export completed four-GPU phases only, from frozen archived evidence.

No model execution, remote access, Pro annotations, or method selection occurs.
Sealed prediction/label artifacts are never opened without --include-sealed and
an already complete 253-sample batch recorded in the terminal worker result.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path

VARIANTS = ('baseline', 'marginal_coverage', 'half_crop', 'mean_head')
KINDS = ('improved', 'regressed', 'changed_both_correct', 'changed_both_wrong')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


class Reader:
    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.hashes = {}

    def bytes(self, name):
        require(Path(name).name == name, 'Expected a direct artifact filename')
        data = (self.run_dir/name).read_bytes()
        previous = self.hashes.setdefault(name, digest(data))
        require(previous == digest(data), 'Evidence changed during export')
        return data

    def json(self, name):
        return json.loads(self.bytes(name))

    def jsonl(self, name):
        return [json.loads(line) for line in self.bytes(name).splitlines() if line.strip()]


def inclusive_hit(point, box):
    require(isinstance(point, list) and len(point) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in point), 'Invalid finite pixel point')
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def category(baseline, variant, baseline_hit, variant_hit):
    if baseline_hit != variant_hit:
        return 'improved' if variant_hit else 'regressed'
    if baseline != variant:
        return 'changed_both_correct' if baseline_hit else 'changed_both_wrong'
    return 'unchanged'


def exact_p(gains, losses):
    n = gains+losses
    return sum(math.comb(n, k) for k in range(gains, n+1))/(1 << n)


def summarize(rows):
    n = len(rows)
    require(n > 0 and len({r['case_id'] for r in rows}) == n, 'Missing or duplicate cases')
    count = Counter(r['change_category'] for r in rows)
    bh = sum(r['baseline_correct'] for r in rows); vh = sum(r['variant_correct'] for r in rows)
    fh = sum(r['common_full_correct'] for r in rows)
    return dict(total=n, baseline_hits=bh, variant_hits=vh, full_hits=fh,
                baseline_accuracy=bh/n, variant_accuracy=vh/n,
                delta_percentage_points=100*(vh-bh)/n,
                gains=count['improved'], losses=count['regressed'], net_gain=vh-bh,
                exact_one_sided_p=exact_p(count['improved'], count['regressed']),
                coordinate_changed=n-count['unchanged'], coordinates_unchanged=count['unchanged'],
                change_categories={k:count[k] for k in KINDS},
                unchanged_both_correct=sum(r['change_category']=='unchanged' and r['baseline_correct'] for r in rows),
                unchanged_both_wrong=sum(r['change_category']=='unchanged' and not r['baseline_correct'] for r in rows),
                full_point_difference_count=sum(r['common_full_point'] != r['variant_full_point'] for r in rows),
                crop_recoveries_when_full_wrong=sum(r['variant_correct'] and not r['common_full_correct'] and not r['variant_full_correct'] for r in rows))


def load_selected_annotations(directory, expected_hashes, selected_ids):
    """Hash both source files, then extract only the authorized completed IDs."""
    names = ('screenspot_desktop_v2.json', 'screenspot_web_v2.json')
    require(set(expected_hashes) == set(names), 'Missing annotation hash contract')
    payloads = {}; hashes = {}
    for name in names:
        payloads[name] = (Path(directory)/name).read_bytes()
        hashes[name] = digest(payloads[name])
        require(hashes[name] == expected_hashes[name], 'Original V2 annotation hash mismatch')
    selected_ids = set(selected_ids); labels = {}; seen = set(); index = 0
    for name in names:
        for source in json.loads(payloads[name]):
            pair = source['img_filename'], source['instruction']
            if pair in seen:
                continue
            seen.add(pair); identity = 'v2-'+str(index)
            if identity in selected_ids:
                labels[identity] = (source, name)
            index += 1
    require(set(labels) == selected_ids, 'Missing selected original annotations')
    return labels, hashes


def verify_phase(reader, phase, variants, selection, prereg_hash, prereg, terminal):
    """Validate complete batch/freeze before any annotation or score-label read."""
    expected_n = 192 if phase == 'dev' else 253
    batch = reader.json(phase+'_batch_metrics.json')
    require(batch['phase'] == phase and batch['total'] == expected_n and batch['all_variants_complete'] is True, 'Incomplete phase metrics')
    require(set(batch['variants']) == set(variants), 'Unexpected phase variant scope')
    require(terminal[phase] == batch, 'Terminal result does not bind this complete batch')
    require(batch['prereg_sha256'] == prereg_hash and batch['selection_sha256'] == reader.hashes['selection.json'], 'Batch/freeze identity mismatch')
    require(batch['data_source_contract_sha256'] == reader.hashes['data_source_contract.json'], 'Batch data contract mismatch')
    require(batch['runtime_guard_verified'] is True and batch['full_coverage'] is True and not batch['errors'], 'Batch validation failed')
    rows = selection[phase]; ids = [r['id'] for r in rows]
    require(len(ids) == len(set(ids)) == expected_n, 'Invalid phase selection coverage')
    predictions = {}; freezes = {}
    for variant in variants:
        prefix = variant+'_'+phase+'_predictions'
        frozen = reader.json(prefix+'_frozen.json')
        records = reader.jsonl(prefix+'.jsonl')
        require(frozen['sha256'] == reader.hashes[prefix+'.jsonl'] and frozen['prereg_sha256'] == prereg_hash and frozen['count'] == expected_n, 'Prediction freeze mismatch')
        require(batch['prediction_artifacts'][variant] == {'predictions_sha256':reader.hashes[prefix+'.jsonl'],'freeze_sha256':reader.hashes[prefix+'_frozen.json']}, 'Batch prediction hashes mismatch')
        require([r['id'] for r in records] == ids, 'Incomplete, duplicate or reordered predictions')
        require(all(prereg['frozen_at_unix'] <= r['started_at'] <= r['finished_at'] <= frozen['timestamp'] < batch['scoring_started_at'] for r in records), 'Prediction/freeze/scoring order mismatch')
        jobs = {}
        for r in records:
            jobs[r['job_prefix']] = max(jobs.get(r['job_prefix'], 0), r['calls_cumulative'])
        require(sum(jobs.values()) == frozen['model_generate_calls'] == batch['variants'][variant]['model_generate_calls'], 'Generate-call accounting mismatch')
        predictions[variant] = records; freezes[variant] = frozen
    # No phase label artifact is read until every required variant passed above.
    return batch, predictions, freezes


def audit_metadata(score_audit, execution_audit, prereg_hash, dev_batch, terminal, winner):
    """Use only already-audited counts for incomplete sealed inference coverage."""
    require(score_audit.get('passed') is True and execution_audit.get('passed') is True, 'Independent audits must pass')
    require(score_audit['preregistration_sha256'] == prereg_hash, 'Independent audit preregistration mismatch')
    require(score_audit['terminal_status'] == terminal['status'], 'Independent audit terminal status mismatch')
    audited_variants=score_audit['phases']['dev']['variants']
    require(set(audited_variants)==set(dev_batch['variants']), 'Independent dev variant scope mismatch')
    for variant, metrics in audited_variants.items():
        batch_metrics=dev_batch['variants'][variant]
        require(set(batch_metrics)-set(metrics) <= {'comparison_control','metric_definitions'}, 'Independent audit omits metric values')
        require(all(value==batch_metrics[key] for key,value in metrics.items()), 'Independent dev metrics mismatch')
    require(execution_audit['metrics']['execution_outcome'] == terminal['status'], 'Execution audit terminal status mismatch')
    require(execution_audit['metrics']['independent_backup_evidence']['manifest_sha256'] == score_audit['backup_manifest_sha256'], 'Independent audits refer to different backups')
    sealed = score_audit['phases'].get('sealed', {})
    coverage = {}
    if terminal['sealed'] is None:
        require(sealed.get('labels_accessed') is False and sealed.get('accuracy_computed') is False, 'Incomplete sealed phase must remain unscored')
        for variant in ('baseline', winner):
            if variant is None:
                continue
            jobs = [job for name, job in sealed.get('jobs', {}).items() if name.startswith(variant+'_sealed_part')]
            if jobs:
                require(all(job['freeze_exists'] is False for job in jobs), 'Unexpected partial sealed freeze')
                coverage[variant] = {'completed_prediction_rows': sum(job['completed_rows'] for job in jobs),
                                     'planned_rows': sum(job['expected_rows'] for job in jobs)}
    return coverage


def export_phase(reader, phase, variants, selection, batch, predictions, freezes, labels):
    saved = reader.json(phase+'_labels_and_scores.json')
    rows = selection[phase]
    require(saved['phase'] == phase and saved['ids'] == [r['id'] for r in rows] and set(saved['variants']) == set(variants), 'Saved score-label scope mismatch')
    comparisons = {}; changes = {}
    for variant in variants:
        records = []
        require(len(saved['variants'][variant]) == len(rows), 'Incomplete score labels')
        for index, (selected, base, current, old_score) in enumerate(zip(rows, predictions['baseline'], predictions[variant], saved['variants'][variant])):
            identity = selected['id']; source, annotation_file = labels[identity]
            require(identity == 'v2-'+str(selected['source_index']) == old_score['id'], 'Original source index mismatch')
            require(source['instruction'] == selected['instruction'] and source['img_filename'] == selected['source_filename'], 'Original filename/instruction mismatch')
            x, y, w, h = source['bbox']; box = [x, y, x+w, y+h]
            require(w > 0 and h > 0 and box == old_score['bbox_xyxy'], 'Original xywh conversion differs')
            b = base['result']['final_prediction']['point']; v = current['result']['final_prediction']['point']
            f = base['result']['full_image_prediction']['point']; own_f = current['result']['full_image_prediction']['point']
            bh, vh, fh, own_fh = [inclusive_hit(p,box) for p in (b,v,f,own_f)]
            require((bh,vh,fh,own_fh) == (old_score['baseline_hit'],old_score['variant_hit'],old_score['full_hit'],old_score['variant_full_hit']), 'Stored hit labels differ from original annotations')
            records.append(dict(campaign='four-gpu-v1', variant=variant, dataset='ScreenSpot-v2', phase=phase,
                partition=('old64' if index<64 else 'new128') if phase=='dev' else 'sealed253',
                case_id=identity, source_index=selected['source_index'], cluster_id=selected['cluster_id'],
                instruction=source['instruction'], image_filename=source['img_filename'],
                baseline_point=b, variant_point=v, baseline_correct=bh, variant_correct=vh,
                coordinate_changed=b!=v, change_category=category(b,v,bh,vh), bbox_xyxy=box,
                coordinate_delta=[v[i]-b[i] for i in (0,1)], euclidean_displacement=math.dist(b,v),
                common_full_point=f, variant_full_point=own_f, common_full_correct=fh, variant_full_correct=own_fh,
                source_annotation_file=annotation_file, source_annotation_sha256=digest(canonical(source).encode()),
                image_encoded_sha256=selected['encoded_sha256'], image_rgb_sha256=selected['rgb_sha256']))
        summary = summarize(records)
        metrics = batch['variants'][variant]
        for key in ['total','baseline_hits','variant_hits','full_hits','gains','losses','net_gain','exact_one_sided_p','full_point_difference_count','crop_recoveries_when_full_wrong']:
            require(summary[key] == metrics[key], 'Recomputed aggregate differs: '+phase+'/'+variant+'/'+key)
        summary.update(model_generate_calls=freezes[variant]['model_generate_calls'],
                       candidate_count=sum(len(r['result']['all_predictions']) for r in predictions[variant]),
                       predictions_sha256=freezes[variant]['sha256'])
        if phase == 'dev':
            summary['by_partition'] = {name:summarize([r for r in records if r['partition']==name]) for name in ['old64','new128']}
            for name, part in summary['by_partition'].items():
                for key in ['total','baseline_hits','variant_hits','gains','losses','net_gain']:
                    require(part[key] == metrics['by_dev_partition'][name][key], 'Development partition score differs')
        comparisons[variant] = summary
        if variant != 'baseline':
            changes[phase+'_'+variant] = [r for r in records if r['coordinate_changed']]
    return comparisons, changes


def checked_selection(reader, dev, prereg_hash):
    decision = reader.json('selection_decision.json')
    eligible = [v for v in VARIANTS[1:] if dev[v]['net_gain']>0 and dev[v]['variant_hits']>=dev[v]['full_hits'] and all(dev[v]['by_partition'][p]['net_gain']>=0 for p in ['old64','new128'])]
    winner = min(eligible,key=lambda v:(-dev[v]['variant_hits'],dev[v]['losses'],dev[v]['model_generate_calls'],VARIANTS.index(v))) if eligible else None
    require(decision['eligible_variants'] == eligible and decision['selected_variant'] == winner and decision['dev_gate_passed'] == bool(eligible), 'Recorded fixed selection decision differs')
    require(decision['prereg_sha256'] == prereg_hash and decision['dev_batch_metrics_sha256'] == reader.hashes['dev_batch_metrics.json'], 'Selection decision hash mismatch')
    return decision


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()


def csv_bytes(rows):
    columns = ['case_id','variant','phase','partition','source_index','cluster_id','instruction','image_filename',
               'baseline_x','baseline_y','variant_x','variant_y','baseline_correct','variant_correct','change_category',
               'bbox_x1','bbox_y1','bbox_x2','bbox_y2','delta_x','delta_y','euclidean_displacement',
               'common_full_correct','variant_full_correct','source_annotation_file','source_annotation_sha256',
               'image_encoded_sha256','image_rgb_sha256']
    output = io.StringIO(newline=''); writer=csv.DictWriter(output,fieldnames=columns,lineterminator='\n');writer.writeheader()
    for r in rows:
        flat={key:r.get(key) for key in columns}
        for prefix,values,suffixes in [('baseline',r['baseline_point'],['x','y']),('variant',r['variant_point'],['x','y']),('bbox',r['bbox_xyxy'],['x1','y1','x2','y2']),('delta',r['coordinate_delta'],['x','y'])]:
            flat.update({prefix+'_'+suffix:value for suffix,value in zip(suffixes,values)})
        writer.writerow(flat)
    return output.getvalue().encode()


def md(value):
    return str(value).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;').replace('|','\\|').replace('\n',' ')


def comparison_table(comparisons):
    output='| 方法 | baseline → variant | 变化（百分点） | 改善 / 退步 | 坐标变化 | 实际 generate |\n|---|---:|---:|---:|---:|---:|\n'
    for name,m in comparisons.items():
        output+=f"| {name} | {m['baseline_hits']}/{m['total']} → {m['variant_hits']}/{m['total']} | {m['delta_percentage_points']:+.4f} | {m['gains']} / {m['losses']} | {m['coordinate_changed']} | {m['model_generate_calls']} |\n"
    return output


def changed_table(rows):
    output='| case ID | 分区 | instruction | baseline → variant 坐标 | 正确性 |\n|---|---|---|---|---|\n'
    for r in rows:
        if r['change_category'] not in ('improved','regressed'):continue
        state='错 → 对' if r['change_category']=='improved' else '对 → 错'
        output+=f"| {md(r['case_id'])} | {r['partition']} | {md(r['instruction'])} | {md(r['baseline_point'])} → {md(r['variant_point'])} | {state} |\n"
    return output


def documents(summary, changes):
    winner=summary['selection']['selected_variant'];sealed=summary['sealed']
    intro='''# 四 GPU 固定开发实验与单候选确认

本轮使用同一 Qwen3-VL-8B-Instruct 权重，同时比较 baseline 和三个单因素变体，没有训练或微调。**以下均为 ScreenSpot-v2 结果，不是新的 ScreenSpot-Pro 报分**；已核验 Pro baseline 仍为 1025/1581 = 64.8324%，不能称为精确复现论文 65.3%。

## 固定方法与数据范围

- `marginal_coverage`：第一 crop 原样保留；第二 crop 在原候选中最大化新增覆盖的 top-attention 点，随后按原总 coverage、原稳定顺序决胜；无新增覆盖时保留原第二 crop。最终聚合的 coverage 字段仍是原总覆盖数。
- `half_crop`：ranked crop 从 1288×728 改成 644×364，测试较小上下文/较少干扰；原 2× resize 不变，不能称为提高目标放大倍率。
- `mean_head`：attention 经原 softmax 后，跨 head 的 max 改成 mean；其余候选生成与最终聚合保持原样。
- 原 prompt、attention layer 24、最多两个 crop、坐标分组阈值 14 px 和模型权重均固定。适配器不新增固定推理阶段，但 crop 去重数量可能变化，实际 generate 次数单独记录，包含 attention-region pass。

dev192 由**已见的 old64 + 已见的 new128**组成，仅用于开发筛选，不能称为新独立测试。另有 253 个未评分簇用于单候选独立确认，保持既有划分，不根据本轮结果重新抽样。四个 dev 方法的所有预测完整冻结后才统一评分。

## dev192 完整结果

'''
    intro+=comparison_table(summary['dev'])
    intro+='\n分区结果如下；baseline 是本轮同一分区实际重新运行的控制，不能套用旧轮分数。\n\n| 方法 | old64 baseline → variant | old64 净变化 | new128 baseline → variant | new128 净变化 |\n|---|---:|---:|---:|---:|\n'
    for name,m in summary['dev'].items():
        a,b=m['by_partition']['old64'],m['by_partition']['new128']
        intro+=f"| {name} | {a['baseline_hits']}/64 → {a['variant_hits']}/64 | {a['net_gain']:+d} | {b['baseline_hits']}/128 → {b['variant_hits']}/128 | {b['net_gain']:+d} |\n"
    intro+=f"\n固定入选门槛是 dev 净收益>0、candidate≥共同 baseline 的 full-image control，且 old64/new128 分别不退步；并列依次看命中数、paired losses、实际 generate 次数、固定变体顺序。记录的 eligible variants：`{', '.join(summary['selection']['eligible_variants']) or 'none'}`；唯一进入确认的方案：`{winner or 'none'}`。不得在确认失败后改测第二名。\n"
    intro+='\n## sealed253 独立确认\n\n'
    if sealed['completed_and_exported']:
        intro+=comparison_table(sealed['comparisons'])
        m=sealed['comparisons'][winner]
        intro+=f"\n单独在这 253 条上计算 paired one-sided exact p = **{m['exact_one_sided_p']:.8g}**，不把 dev 合并进去。确认门槛结果：**{'通过' if sealed['confirmation_passed'] else '未通过'}**。门槛同时要求净收益>0、p≤0.05、candidate≥共同 full-only control，并至少保留一个自身 full 与共同 full 都错、crop 修复成功的案例；full-only 比较只是描述性控制。\n"
        intro+='\n通过此门槛仅允许下一步另行冻结和审计 Pro 实现，本导出不包含 Pro 评测，不能据此宣称 Pro 提升。\n'
    else:
        intro+=f"终态记录为 `{summary['execution']['status']}`；sealed **未完整完成/未获准导出评分**。因此不展示 sealed 准确率、局部命中数、p 值或 case 差异，不能把不完整推理当成独立确认成功。只保留已完整冻结、评分的 dev192。\n"
        if sealed.get('inference_coverage_from_independent_audit'):
            counts=sealed['inference_coverage_from_independent_audit']
            intro+='\n审计记录的推理完成行数：'+ '；'.join(f"`{v}` {m['completed_prediction_rows']}/{m['planned_rows']}" for v,m in counts.items())+'。这是无正确性信息的覆盖计数，不是命中数；导出工具没有打开任何 sealed 预测或 score-label 文件。\n'
    intro+='\n## 相对同轮 baseline 的变化 cases\n\nJSON/CSV 保存所有最终坐标变化，包括两者都对、两者都错的坐标移动；正文仅列正确性改变。`source_annotation_sha256` 为原始 V2 标注行的 canonical JSON SHA256，图片哈希和簇 ID 同时保留。bbox 从原像素 xywh 转成 xyxy，命中包含边界。截图未复制。\n'
    for key,rows in changes.items():
        phase,variant=key.split('_',1)
        q=Counter(r['change_category'] for r in rows)
        intro+=f"\n### {phase} / {variant}\n\n全部 {len(rows)} 个坐标变化：改善 {q['improved']}，退步 {q['regressed']}，两者都对 {q['changed_both_correct']}，两者都错 {q['changed_both_wrong']}。完整 [JSON](../results/four_gpu_{key}_case_changes.json) / [CSV](../results/four_gpu_{key}_case_changes.csv)。\n\n"
        intro+=changed_table(rows)
    intro+=f"\n## 执行、来源与边界\n\n终态：`{summary['execution']['status']}`。记录的总模型 worker GPU 时间为 {summary['execution']['gpu_seconds']:.3f} GPU·秒，预注册预算为 {summary['execution']['budget_gpu_seconds']} GPU·秒；墙钟时间为 {summary['execution']['wall_seconds']:.3f} 秒。GPU·秒是多 worker 生命周期求和；预留每个活动 worker 的清理预算后会提前停止，实际累计低于 3600 不等于允许继续推理。\n"
    intro+='''
[机器可读汇总](../results/four_gpu_summary.json) 保留各阶段原预测冻结 SHA、preregistration SHA、selection SHA、提供的独立审计报告 SHA，以及导出中实际读取的证据哈希。当前 case 包不是完整原始证据；外部读者不能仅凭哈希重新计算未发布的完整历史运行。

筛选集与确认集按已有近重复簇隔离，但不意味着所有语义相关性都被去除。标注进程会在预测完整冻结后解析完整 desktop/web 文件，以恢复原索引，仅提取当前完整阶段的 IDs 评分；这不能解释为已获得其他阶段分数，也不是 OS 级“从未读取其他字节”的保证。事后 case 导出用于结果披露，不用于改变本轮已冻结方法。

来源：[MVP](https://github.com/ZJUSCL/MVP)，原源码 commit `988ff3c61b9f7632d780ae27c83260de75b3c95f`；[ScreenSpot-v2 固定版本](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c)，数据卡标记 Apache-2.0。模型 revision、实际冻结源码和输入 revision 见机器可读汇总。

[导出工具](../tools/export_four_gpu_cases.py) 只读取完整归档和原 V2 标注，不运行模型、GPU 或远端命令，也不读取 Pro 标注。默认只导出 dev；仅在独立确认完整审计后增加 `--include-sealed`。原始日志、worker 会话、主机目录、代理和认证配置不随 case 包发布。

```bash
python tools/export_four_gpu_cases.py \\
  --run-dir <completed-backup-four-gpu-directory> \\
  --annotations-dir <original-screenspot-v2-annotations> \\
  --audit-report <independent-score-audit.json> \\
  --execution-audit <independent-execution-audit.json> --output-root .
# 独立确认完整审计后才增加 --include-sealed；使用 --verify-only 进行字节一致性复核。
```
'''
    readme='''## 四 GPU 固定开发实验

使用同一 8B 模型，比较第二 crop 新增覆盖、较小 crop 上下文、mean-head attention 三个固定变体。dev192 是已见开发数据，独立确认只允许唯一入选方案。

'''
    readme+=comparison_table(summary['dev'])
    readme+=f"\n唯一入选方案：`{winner or 'none'}`。"
    readme+=('sealed253 已完整评估，确认门槛'+('通过' if sealed['confirmation_passed'] else '未通过')+'。' if sealed['completed_and_exported'] else 'sealed253 未完整完成，不报告部分准确率或确认成功。')
    readme+=' **这些都是 ScreenSpot-v2 结果；没有新的 ScreenSpot-Pro 报分。** [方法、分区结果和全部变化 cases](docs/FOUR_GPU_EXPERIMENT.md)。\n'
    return intro.encode(),readme.encode()


def export(args):
    reader=Reader(args.run_dir)
    prereg=reader.json('preregistration.json');prereg_hash=reader.hashes['preregistration.json']
    require(prereg['experiment_id']=='four-gpu-v1' and prereg['variants']==list(VARIANTS), 'Unexpected campaign or variants')
    for name,h in prereg['implementation_sha256'].items():
        require(digest(reader.bytes(name))==h, 'Frozen implementation/input hash mismatch: '+name)
    selection=reader.json('selection.json');contract=reader.json('data_source_contract.json')
    terminal=reader.json('worker_result.json')
    require(terminal['dev'] is not None and terminal['prereg_sha256']==prereg_hash and terminal['pro']=='not_run', 'No complete dev or unexpected Pro execution')
    require(len(selection['dev'])==192 and len(selection['sealed'])==253, 'Selection size differs')
    require(len({r['cluster_id'] for phase in selection.values() for r in phase})==445, 'Cluster overlap or duplicate selection')
    dev_batch,dev_predictions,dev_freezes=verify_phase(reader,'dev',VARIANTS,selection,prereg_hash,prereg,terminal)
    # Default path never opens sealed prediction, freeze or score-label files.
    decision_raw=reader.json('selection_decision.json');winner=decision_raw['selected_variant']
    audit_bytes=Path(args.audit_report).read_bytes();audit=json.loads(audit_bytes)
    execution_audit_bytes=Path(args.execution_audit).read_bytes();execution_audit=json.loads(execution_audit_bytes)
    incomplete_coverage=audit_metadata(audit,execution_audit,prereg_hash,dev_batch,terminal,winner)
    sealed_state=dict(completed_and_exported=False,accuracy_reported=False,status=terminal['status'])
    if incomplete_coverage:sealed_state['inference_coverage_from_independent_audit']=incomplete_coverage
    sealed_data=None
    if args.include_sealed:
        require(terminal['sealed'] is not None and winner in VARIANTS[1:], 'No complete authorized sealed batch; refusing partial sealed export')
        require(decision_raw['dev_gate_passed'] is True and decision_raw['prereg_sha256']==prereg_hash, 'Sealed authorization missing')
        sealed_data=verify_phase(reader,'sealed',['baseline',winner],selection,prereg_hash,prereg,terminal)
    selected_ids=[r['id'] for r in selection['dev']]
    if args.include_sealed:selected_ids += [r['id'] for r in selection['sealed']]
    labels,annotation_hashes=load_selected_annotations(args.annotations_dir,contract['annotation_sha256'],selected_ids)
    require(dev_batch['annotation_sha256']==annotation_hashes, 'Dev scored annotation source mismatch')
    if args.include_sealed:require(sealed_data[0]['annotation_sha256']==annotation_hashes, 'Sealed scored annotation source mismatch')
    dev,changes=export_phase(reader,'dev',VARIANTS,selection,dev_batch,dev_predictions,dev_freezes,labels)
    decision=checked_selection(reader,dev,prereg_hash)
    if args.include_sealed:
        sealed_batch,sealed_predictions,sealed_freezes=sealed_data
        require(sealed_batch['selection_decision_sha256']==reader.hashes['selection_decision.json'], 'Sealed decision hash mismatch')
        sealed_comparisons,sealed_changes=export_phase(reader,'sealed',['baseline',winner],selection,sealed_batch,sealed_predictions,sealed_freezes,labels)
        confirmation=reader.json('confirmation_decision.json');m=sealed_comparisons[winner]
        passed=m['net_gain']>0 and m['exact_one_sided_p']<=.05 and m['variant_hits']>=m['full_hits'] and m['crop_recoveries_when_full_wrong']>0
        require(confirmation['passed']==passed and confirmation['winner']==winner and confirmation['prereg_sha256']==prereg_hash and confirmation['sealed_batch_metrics_sha256']==reader.hashes['sealed_batch_metrics.json'], 'Confirmation decision differs')
        sealed_state=dict(completed_and_exported=True,accuracy_reported=True,comparisons=sealed_comparisons,confirmation_passed=passed)
        changes.update(sealed_changes)
    summary=dict(schema_version=1,campaign='four-gpu-v1',dataset='ScreenSpot-v2',dataset_revision=prereg['development_dataset_revision'],
        model={'name':'Qwen3-VL-8B-Instruct','revision':prereg['model_revision'],'training':False},
        dev=dev,selection={key:decision[key] for key in ['dev_gate_passed','selected_variant','eligible_variants']},sealed=sealed_state,
        execution={key:terminal[key] for key in ['status','gpu_seconds','wall_seconds','started_at','finished_at']},
        pro={'executed':False,'new_accuracy_claimed':False,'accepted_baseline_correct':1025,'total':1581},
        provenance={'preregistration_sha256':prereg_hash,'selection_sha256':reader.hashes['selection.json'],'original_annotation_sha256':annotation_hashes,
                    'upstream_source_sha256':dev_batch['original_source_sha256'],
                    'audit_report_sha256':digest(audit_bytes),'audit_passed':audit['passed'],
                    'execution_audit_sha256':digest(execution_audit_bytes),'execution_audit_passed':execution_audit['passed'],
                    'exporter_sha256':digest(Path(__file__).read_bytes()),
                    'evidence_sha256':dict(sorted(reader.hashes.items()))},
        boundaries=['dev192 is previously seen development data, partitioned old64/new128; not independent confirmation.',
                    'Only the preselected single candidate may be evaluated on sealed253.',
                    'No partial sealed accuracy or cases are exported; no Pro annotations are read.',
                    'Changed-case files include all final-point moves, including correctness-preserving changes.',
                    'Source annotations use pixel xywh; exported bbox uses inclusive pixel xyxy.'])
    summary['execution']['budget_gpu_seconds']=prereg['budget_gpu_seconds']
    doc,readme=documents(summary,changes)
    artifacts={Path('docs/FOUR_GPU_EXPERIMENT.md'):doc,Path('docs/README_FOUR_GPU_SECTION.md'):readme,Path('results/four_gpu_summary.json'):json_bytes(summary)}
    for key,rows in changes.items():
        phase,variant=key.split('_',1)
        metrics=dev[variant] if phase=='dev' else sealed_state['comparisons'][variant]
        artifacts[Path('results')/('four_gpu_'+key+'_case_changes.json')]=json_bytes({'phase':phase,'variant':variant,'summary':metrics,'cases':rows})
        artifacts[Path('results')/('four_gpu_'+key+'_case_changes.csv')]=csv_bytes(rows)
    for relative,data in artifacts.items():
        target=args.output_root/relative
        if args.verify_only:require(target.is_file() and target.read_bytes()==data,'Export differs: '+str(relative))
        else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    print(json.dumps({'mode':'verify-only' if args.verify_only else 'export','artifact_count':len(artifacts),
                      'sealed_exported':args.include_sealed,'changed_cases':{key:len(rows) for key,rows in changes.items()}},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True,type=Path)
    parser.add_argument('--annotations-dir',required=True,type=Path)
    parser.add_argument('--audit-report',required=True,type=Path)
    parser.add_argument('--execution-audit',required=True,type=Path)
    parser.add_argument('--include-sealed',action='store_true')
    parser.add_argument('--output-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--verify-only',action='store_true')
    export(parser.parse_args())
