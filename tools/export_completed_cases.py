#!/usr/bin/env python3
"""Export completed, fixed experiments from archived evidence; no inference.

Only case-difference artifacts and documentation are written. Original archives
are read-only. Case inspection here is retrospective reporting, not method search.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path

BASE = Path('backups/20261022T1244Z-baseline')
CENTROID = Path('backups/20261022T1304Z-centroid-v1/post_baseline_runs/20261022T113612Z-0083ff48-full-centroid-v1')
CONTEXT = Path('backups/20261022T135429Z-context-v1/development/context-v1')
V2 = Path('backups/20261022T135429Z-context-v1/development/screenspot-v2-v1')
VOTE = Path('backups/20261022T145542Z-vote-dedup-completed/development/vote-dedup-v1-recovery1')
RUN = BASE / 'runs/20261022T113612Z-0083ff48-full'
PRO_REVISION = '210e78d3844251110bff86c95835ebd37a6930fa'
V2_REVISION = '5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c'
MODEL_REVISION = '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
CATEGORIES = ('improved', 'regressed', 'changed_both_correct', 'changed_both_wrong')


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def row_hash(row):
    return sha(canonical(row).encode())


class Evidence:
    def __init__(self, root):
        self.root = Path(root)
        self.hashes = {}

    def bytes(self, relative, public_name):
        value = (self.root / relative).read_bytes()
        digest = sha(value)
        require(public_name not in self.hashes or self.hashes[public_name] == digest, 'Input changed during export')
        self.hashes[public_name] = digest
        return value

    def json(self, relative, public_name):
        return json.loads(self.bytes(relative, public_name))

    def jsonl(self, relative, public_name):
        return [json.loads(line) for line in self.bytes(relative, public_name).splitlines() if line.strip()]


def hit(point, box):
    require(len(point) == 2 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in point), 'Invalid finite point')
    require(len(box) == 4 and box[0] <= box[2] and box[1] <= box[3], 'Invalid xyxy box')
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def make_case(*, experiment, dataset, split, identity, source_index, source,
              annotation_file, baseline, variant, box, reason, image_sha=None,
              original_input_sha=None):
    baseline, variant = list(baseline), list(variant)
    bh, vh = hit(baseline, box), hit(variant, box)
    moved = baseline != variant  # Numeric equality; no rounding/tolerance filter.
    category = ('improved' if vh else 'regressed') if bh != vh else (
        ('changed_both_correct' if bh else 'changed_both_wrong') if moved else 'unchanged')
    return dict(experiment=experiment, dataset=dataset, split=split, case_id=identity,
                source_index=source_index, instruction=source['instruction'],
                image_filename=source['img_filename'], baseline_point=baseline,
                variant_point=variant, baseline_correct=bh, variant_correct=vh,
                coordinate_changed=moved, change_category=category, bbox_xyxy=list(box),
                coordinate_delta=[variant[i] - baseline[i] for i in (0, 1)],
                euclidean_displacement=math.dist(baseline, variant), variant_reason=reason,
                source_annotation_file=annotation_file, source_annotation_sha256=row_hash(source),
                original_baseline_input_sha256=original_input_sha,
                image_encoded_sha256=image_sha)


def summarize(name, rows, revision, inference_cost, not_evaluated):
    require(len({r['case_id'] for r in rows}) == len(rows), 'Duplicate exported case IDs')
    counts = Counter(r['change_category'] for r in rows)
    n = len(rows); bh = sum(r['baseline_correct'] for r in rows); vh = sum(r['variant_correct'] for r in rows)
    changed = [r for r in rows if r['coordinate_changed']]
    summary = dict(experiment=name, dataset=rows[0]['dataset'], split=rows[0]['split'],
                   dataset_revision=revision, total=n, baseline_correct=bh, variant_correct=vh,
                   baseline_accuracy=bh/n, variant_accuracy=vh/n,
                   delta_percentage_points=100*(vh-bh)/n,
                   coordinate_changed=len(changed), coordinates_unchanged=n-len(changed),
                   change_categories={k: counts[k] for k in CATEGORIES},
                   unchanged_both_correct=sum(not r['coordinate_changed'] and r['baseline_correct'] for r in rows),
                   unchanged_both_wrong=sum(not r['coordinate_changed'] and not r['baseline_correct'] for r in rows),
                   model_weights_changed=False, inference_cost=inference_cost,
                   not_evaluated=not_evaluated, observed_improvement=vh>bh)
    require(counts['improved'] - counts['regressed'] == vh-bh, 'Paired counts inconsistent')
    require(sum(summary['change_categories'].values()) == len(changed), 'Change category coverage differs')
    return summary, changed


def export_centroid(evidence):
    manifest = evidence.json(RUN/'rank-000.manifest.json', 'accepted_baseline/manifest.json')
    labels = {}
    for filename in manifest['annotation_file_order']:
        name = 'screenspot_pro_annotations/' + filename
        data = evidence.json(BASE/'data/ScreenSpot-Pro/annotations'/filename, name)
        require(evidence.hashes[name] == manifest['annotation_sha256'][filename], 'Original Pro annotation file hash mismatch')
        for row in data:
            require(row['id'] not in labels, 'Duplicate Pro annotation ID')
            labels[row['id']] = (row, filename)
    original = []
    for rank in (0, 1):
        original.extend(evidence.jsonl(RUN/f'rank-{rank:03d}.jsonl', f'accepted_baseline/rank-{rank:03d}.jsonl'))
    original.sort(key=lambda r: r['index'])
    require(len(original) == 1581 and [r['index'] for r in original] == list(range(1581)), 'Baseline coverage mismatch')
    predictions = evidence.json(CENTROID/'predictions.json', 'centroid/predictions.json')
    recorded = evidence.json(CENTROID/'result.json', 'centroid/result.json')
    require(evidence.hashes['centroid/predictions.json'] == recorded['predictions_sha256'], 'Centroid freeze hash mismatch')
    require([p['id'] for p in predictions] == [r['id'] for r in original], 'Centroid prediction order mismatch')
    rows = []
    for old, prediction in zip(original, predictions):
        require(old['status'] == 'success', 'Baseline failed record')
        source, filename = labels[old['id']]
        require(row_hash(source) == old['input_sha256'], 'Original input fingerprint mismatch')
        require(source['img_filename'] == old['filename'], 'Pro image identity mismatch')
        case = make_case(experiment='centroid-v1', dataset='ScreenSpot-Pro', split='full_test',
                         identity=old['id'], source_index=old['index'], source=source,
                         annotation_file=filename, baseline=old['result']['final_prediction']['point'],
                         variant=prediction['point'], box=source['bbox'],
                         reason='arithmetic_mean_of_unchanged_winning_group',
                         original_input_sha=old['input_sha256'])
        require(case['baseline_correct'] == old['result']['final_prediction']['in_bbox'], 'Pro baseline stored score mismatch')
        group = old['result']['largest_group']
        require(case['variant_point'] == [math.fsum(p['point'][axis] for p in group)/len(group) for axis in (0, 1)], 'Centroid output does not equal frozen method')
        rows.append(case)
    summary, changes = summarize('centroid-v1', rows, PRO_REVISION,
                                {'additional_model_calls': 0, 'operation': 'CPU average of existing winning-group points'}, [])
    require((summary['total'], summary['baseline_correct'], summary['variant_correct'], summary['change_categories']['improved'], summary['change_categories']['regressed']) == (1581, 1025, 1021, 2, 6), 'Centroid counts differ from verified result')
    require(summary['baseline_correct'] == recorded['evaluation']['baseline_correct'] and summary['variant_correct'] == recorded['evaluation']['variant_correct'], 'Centroid aggregate mismatch')
    return summary, changes


def load_v2(evidence):
    rows = []; seen = set()
    for platform in ('desktop', 'web'):
        filename = f'screenspot_{platform}_v2.json'
        for source in evidence.json(V2/'download'/filename, 'screenspot_v2_annotations/'+filename):
            pair = source['img_filename'], source['instruction']
            if pair in seen:
                continue
            seen.add(pair); rows.append((source, filename, platform))
    require(len(rows) == 770, 'V2 desktop/web deduplicated pool differs')
    return rows


def export_development(evidence, dataset_rows, kind):
    is_context = kind == 'context'
    directory = CONTEXT if is_context else VOTE
    split = 'dev' if is_context else 'screen'
    name = 'context-v1' if is_context else 'vote-dedup-v1-recovery1'
    selection = evidence.json(directory/'selection.json', kind+'/selection.json')[split]
    predictions = evidence.jsonl(directory/f'{split}_predictions.jsonl', kind+'/predictions.jsonl')
    frozen = evidence.json(directory/f'{split}_predictions_frozen.json', kind+'/predictions_frozen.json')
    scores = evidence.json(directory/f'{split}_labels_and_scores.json', kind+'/labels_and_scores.json')
    metrics = evidence.json(directory/f'{split}_metrics.json', kind+'/metrics.json')
    require(evidence.hashes[kind+'/predictions.jsonl'] == frozen['sha256'] == metrics['prediction_sha256'], 'Development prediction freeze hash mismatch')
    require([r['id'] for r in selection] == [p['id'] for p in predictions] == [r['id'] for r in scores], 'Development order/coverage mismatch')
    pool = evidence.json(V2/'pool_manifest.json', 'screenspot_v2/pool_manifest.json') if is_context else None
    if is_context:
        eligibility = evidence.json(directory/'eligibility.json', kind+'/eligibility.json')
        require(evidence.hashes['screenspot_v2/pool_manifest.json'] == eligibility['pool_sha256'], 'Context pool hash mismatch')
    else:
        contract = evidence.json(directory/'data_source_contract.json', kind+'/data_source_contract.json')
        require(all(evidence.hashes['screenspot_v2_annotations/'+filename] == expected for filename, expected in contract['annotation_sha256'].items()), 'Vote original V2 annotation hashes mismatch')
    rows = []
    for chosen, prediction, saved in zip(selection, predictions, scores):
        i = chosen['source_index']; source, filename, platform = dataset_rows[i]
        require(chosen['id'] == 'v2-'+str(i) and chosen['instruction'] == source['instruction'], 'V2 source identity mismatch')
        if is_context:
            require(pool['rows'][i]['img_filename'] == source['img_filename'], 'Context original filename mismatch')
            require(pool['images'][source['img_filename']]['encoded_sha256'] == chosen['encoded_sha256'], 'Context image hash mismatch')
        else:
            require(chosen['source_filename'] == source['img_filename'], 'Vote original filename mismatch')
        x, y, w, h = source['bbox']; box = [x, y, x+w, y+h]
        require(box == saved['bbox_xyxy'], 'Saved development bbox differs from original xywh conversion')
        variant = prediction['variant_point'] if is_context else prediction['variant']['point']
        reason = prediction['reason'] if is_context else prediction['variant']['reason']
        case = make_case(experiment=name, dataset='ScreenSpot-v2', split=split,
                         identity=chosen['id'], source_index=i, source=source,
                         annotation_file=filename, baseline=prediction['baseline']['final_prediction']['point'],
                         variant=variant, box=box, reason=reason,
                         image_sha=chosen['encoded_sha256'])
        require(case['baseline_correct'] == saved['baseline_hit'] and case['variant_correct'] == saved['context_hit' if is_context else 'variant_hit'], 'Stored development scores mismatch')
        rows.append(case)
    context_calls = sum(p['context'] is not None for p in predictions) if is_context else 0
    cost = {'additional_model_calls': context_calls, 'maximum_additional_calls_per_sample': 1} if is_context else {
        'additional_model_calls_for_selector': 0, 'baseline_generate_calls': frozen['model_generate_calls'],
        'baseline_candidate_count': sum(len(p['baseline']['all_predictions']) for p in predictions),
        'attention_passes': len(predictions)}
    summary, changes = summarize(name, rows, V2_REVISION, cost,
                                ['ScreenSpot-v2 holdout32', 'ScreenSpot-Pro'] if is_context else ['ScreenSpot-v2 sealed253', 'ScreenSpot-Pro'])
    expected = (64, 59, 59, 0, 0) if is_context else (128, 123, 121, 2, 4)
    require((summary['total'], summary['baseline_correct'], summary['variant_correct'], summary['change_categories']['improved'], summary['change_categories']['regressed']) == expected, 'Development aggregate differs from verified result')
    require(summary['baseline_correct'] == metrics['baseline_hits'] and summary['variant_correct'] == metrics['context_hits' if is_context else 'variant_hits'], 'Development aggregate score mismatch')
    if is_context:
        require(context_calls == metrics['context_calls'] == 64, 'Context call count differs')
    else:
        summary.update(full_image_control_correct=metrics['full_hits'], gate_passed=False)
    return summary, changes


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()


def csv_bytes(rows):
    fields = ['case_id','dataset','split','source_index','instruction','image_filename',
              'baseline_x','baseline_y','variant_x','variant_y','baseline_correct','variant_correct',
              'change_category','bbox_x1','bbox_y1','bbox_x2','bbox_y2','delta_x','delta_y',
              'euclidean_displacement','variant_reason','source_annotation_file',
              'source_annotation_sha256','original_baseline_input_sha256','image_encoded_sha256']
    stream = io.StringIO(newline=''); writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n'); writer.writeheader()
    for row in rows:
        flat = {k: row.get(k) for k in fields}
        for prefix, values, suffixes in [('baseline', row['baseline_point'], ['x','y']),
                                       ('variant', row['variant_point'], ['x','y']),
                                       ('bbox', row['bbox_xyxy'], ['x1','y1','x2','y2']),
                                       ('delta', row['coordinate_delta'], ['x','y'])]:
            flat.update({prefix+'_'+suffix: value for suffix, value in zip(suffixes, values)})
        writer.writerow(flat)
    return stream.getvalue().encode()


def md(value):
    return str(value).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;').replace('|','\\|').replace('\n',' ')


def case_table(rows):
    text = '| case ID | instruction | baseline → variant 坐标 | 正确性 |\n|---|---|---|---|\n'
    for row in rows:
        state = {'improved':'错 → 对','regressed':'对 → 错','changed_both_correct':'对 → 对（坐标变动）','changed_both_wrong':'错 → 错（坐标变动）'}[row['change_category']]
        text += f"| {md(row['case_id'])} | {md(row['instruction'])} | {md(row['baseline_point'])} → {md(row['variant_point'])} | {state} |\n"
    return text


def document(summaries, changes):
    c, x, v = (summaries[k] for k in ['centroid','context','vote_dedup'])
    out = '''# 已完成的三次 MVP 改动：结果与逐 case 差异

这三次尝试均基于同一套 **Qwen3-VL-8B-Instruct 权重**，没有训练、微调或更换模型。已接受的 ScreenSpot-Pro baseline 为 **1025/1581 = 64.8324%**；论文中的 **65.3% 尚未精确复现**，因此本报告的比较基准是本地已核验 baseline。

本报告从已完成、已冻结的预测和原始标注机械导出，重新计算 inclusive bbox 命中情况，并核对既有评测计数。case 复盘只用于结果报告，不用于选择或调整后续方法。不同实验的数据集和样本子集不同，不能把它们的百分比横向比较成 ScreenSpot-Pro 最终分数。

## 结果总表

| 改动 | 实际评估范围 | baseline | 改动后 | 变化（百分点） | 改善 / 退步 | 仅坐标变化、命中不变 | 后续范围 |
|---|---|---:|---:|---:|---:|---:|---|
'''
    for key, scope, untested in [('centroid','ScreenSpot-Pro 全量 1581','已完成一次 Pro 评估'),('context','ScreenSpot-v2 dev64','holdout32 / Pro 未评估'),('vote_dedup','ScreenSpot-v2 fresh screen128','sealed253 / Pro 未评估')]:
        s=summaries[key]; q=s['change_categories']
        out += f"| {s['experiment']} | {scope} | {s['baseline_correct']}/{s['total']} ({100*s['baseline_accuracy']:.4f}%) | {s['variant_correct']}/{s['total']} ({100*s['variant_accuracy']:.4f}%) | {s['delta_percentage_points']:+.4f} | {q['improved']} / {q['regressed']} | {q['changed_both_correct']+q['changed_both_wrong']} | {untested} |\n"
    out += '''
## 1. centroid-v1：改获胜组的最终点

保留原来的视图、候选坐标、分组和获胜组，把组内 coverage 最高成员的坐标改为该组所有坐标的算术平均，保留浮点值。它只做 CPU 后处理，**没有新增模型调用**。

全量 ScreenSpot-Pro 从 1025 降至 1021，改善 2 例、退步 6 例；这次固定尝试是负结果，没有提高最终报分。

'''
    out += f"全部 **{c['coordinate_changed']}** 个坐标发生变化的 case 均保存在 [JSON](../results/centroid_case_changes.json) 和 [CSV](../results/centroid_case_changes.csv)。其中两者都对 {c['change_categories']['changed_both_correct']} 例、两者都错 {c['change_categories']['changed_both_wrong']} 例。下表列出全部 8 个正确性变化的 case：\n\n"
    out += case_table([r for r in changes['centroid'] if r['change_category'] in ['improved','regressed']])
    out += '''
## 2. context-v1：增加一个较宽上下文视图

将第一个 crop 的宽、高各扩大 1.5 倍并限制在图像范围内，再用原模型预测一次。新点若支持原获胜组则保留原结果；若支持其他旧候选，则按距离、coverage、原顺序选择受支持的旧候选；没有支持或输出无效时保留原结果。新点与旧点的一致性仍用 x/y 两轴各 14 px。此方法最终选择旧候选，不直接输出新视图坐标。

实际 dev64 上额外执行了 **64 次 context 推理**。结果为 59/64 → 59/64，改善 0、退步 0，未获得命中数收益，故没有继续 holdout32 或 ScreenSpot-Pro 评估。

'''
    out += f"相同命中数不意味着坐标完全相同：实际 **{x['coordinate_changed']}** 个最终坐标变化，两者都对 {x['change_categories']['changed_both_correct']} 例、两者都错 {x['change_categories']['changed_both_wrong']} 例。以下列出所有坐标变化 case；完整字段见 [JSON](../results/context_case_changes.json) / [CSV](../results/context_case_changes.csv)。\n\n"
    out += case_table(changes['context'])
    out += '''
## 3. vote-dedup-v1：减少高度重合 crop 的重复投票

保留原候选和坐标分组，把 crop 间 IoU≥0.5 的关系组成连通分量；一个分量在一个坐标组内最多计一票，全图单独计票。最高票并列且包含全图组时选择全图点，否则沿用 coverage 决胜和组选点；原全图输出无法按原整数 parser 解析时保留原结果。它只改变后处理，**selector 没有新增模型调用**。

正式执行名为 `vote-dedup-v1-recovery1`，算法与原冻结版相同。最初派发曾输出含 Pro bbox 的 manifest，已在模型调用前中止，保留为不合规中止事件；recovery 使用确定性 Python 流程，不能把旧事件追溯认定为合规。

新 screen128 使用近重复簇隔离，排除了旧 dev64 触及的簇；结果为 123/128 → 121/128，改善 2、退步 4。全图 control 也是 121/128。由于固定 screen gate 要求 candidate>baseline 且 candidate≥full-only，第一项失败，执行停止；**253 条 sealed 和 ScreenSpot-Pro 没有推理或评分**。

本轮记录 475 次模型 generate：128 次全图预测 + 219 次 crop 预测 + 128 次 attention-region pass，共 347 个候选。475 不能直接当作候选个数，也不是投票方法额外调用模型的次数。

'''
    out += f"共有 **{v['coordinate_changed']}** 个最终坐标变化，其中两者都对 {v['change_categories']['changed_both_correct']} 例、两者都错 {v['change_categories']['changed_both_wrong']} 例。以下列出全部 6 个正确性变化的 case；其余坐标变化及完整字段见 [JSON](../results/vote_dedup_case_changes.json) / [CSV](../results/vote_dedup_case_changes.csv)。\n\n"
    out += case_table([r for r in changes['vote_dedup'] if r['change_category'] in ['improved','regressed']])
    out += '''
## 数据范围与导出定义

- `improved`：baseline 错、variant 对；`regressed`：baseline 对、variant 错。
- `changed_both_correct` / `changed_both_wrong`：坐标确实变化，但两者都对 / 都错。坐标按数值精确比较，不先四舍五入；整数与数值相等的浮点数视为相同。
- case 文件包含**所有最终坐标变化**，不是仅挑选改善或退步的案例。未变化的 case 不逐条导出，其总量及命中情况保留在 [summary.json](../results/summary.json)。
- JSON 保留 instruction、原数据集图片文件名、baseline/variant 坐标、原始 bbox 转换后的像素 `xyxy`、命中判定、变化类型和可复核的输入哈希；CSV 提供同样核心字段。截图未复制。
- ScreenSpot-Pro 原标注是像素 `xyxy`。ScreenSpot-v2 原标注是像素 `xywh`，导出前转换为 `[x,y,x+w,y+h]`。两者都使用包含边界的命中判定。
- `source_annotation_sha256` 是原始 annotation row 按 UTF-8、JSON sorted keys、紧凑分隔符、`ensure_ascii=False` 编码后的 SHA256。Pro 的该哈希另与 baseline 保存的 `input_sha256` 对齐。V2 同时保留已记录的图片字节 SHA256；没有经过核验的图片哈希留空。
- V2 的 `v2-N` ID 来自 desktop 后 web 的顺序，按 `(img_filename,instruction)` 保留首个唯一记录，再取零起始索引 N。case 导出逐条核对 selection、预测和标签身份。

这些 dev 子集较小、baseline 准确率较高，而且 dev64 与 screen128 的抽样/隔离规则不同；结果只适用于各自固定范围。screen scorer 在所有预测冻结后解析完整 desktop/web 标注文件以恢复原索引，然后仅对 screen IDs 评分输出。因此“sealed 未评分”不等于“其原始标注字节从未被评分进程读取”；不能把整份文件被解析解释成已经产生 sealed 分数。现有日志、claim 和输出是记录证据，没有 OS 级文件访问审计来证明绝对没有未记录的访问。

## 来源与复核

- [MVP 原仓库](https://github.com/ZJUSCL/MVP)，基线源码 commit `988ff3c61b9f7632d780ae27c83260de75b3c95f`。
- [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/tree/210e78d3844251110bff86c95835ebd37a6930fa)，revision `210e78d3844251110bff86c95835ebd37a6930fa`。
- [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c)，revision `5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c`；下载的数据卡标记为 Apache-2.0。
- 模型：Qwen3-VL-8B-Instruct，revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`；attention layer 24、最多 2 个 crop、原聚合规则为已核验 baseline 配置。

[导出脚本](../tools/export_completed_cases.py) 只读已有证据，不加载模型、不跑 GPU、不执行远端操作。原始运行日志、worker 会话、内部部署信息和截图不属于这批导出文件。复核需要保留对应备份目录结构的 evidence root；它不是本公开 case 包中的文件。

```bash
python tools/export_completed_cases.py --evidence-root <evidence-root>
python tools/export_completed_cases.py --evidence-root <evidence-root> --verify-only
```

脚本重新核对预测冻结 SHA256、原标注身份及各方法的总分、改善/退步数，然后导出结果；`--verify-only` 比较重新生成的文件字节，不覆盖已有报告。summary 内保存本次使用的证据文件 SHA256，路径名为不含主机目录的逻辑名称。
'''
    return out.encode()


def export(source_root, output_root, verify_only=False):
    evidence = Evidence(source_root)
    summaries = {}; changes = {}
    summaries['centroid'], changes['centroid'] = export_centroid(evidence)
    dataset_rows = load_v2(evidence)
    summaries['context'], changes['context'] = export_development(evidence, dataset_rows, 'context')
    summaries['vote_dedup'], changes['vote_dedup'] = export_development(evidence, dataset_rows, 'vote')
    summary = dict(schema_version=1, purpose='Retrospective export of all changed final coordinates; not used to choose new methods',
                   accepted_pro_baseline={'correct':1025,'total':1581,'accuracy':1025/1581},
                   paper_65_3_exactly_reproduced=False, model={'name':'Qwen3-VL-8B-Instruct','revision':MODEL_REVISION,'weights_changed':False},
                   experiments=summaries, input_evidence_sha256=dict(sorted(evidence.hashes.items())),
                   hash_definition='SHA256 of exact evidence bytes; per-case source_annotation_sha256 instead hashes canonical original annotation JSON.',
                   included='All cases with numerically different final coordinates, including correctness-preserving moves.',
                   excluded=['screenshots','raw execution logs','worker transcripts','internal deployment/network metadata','unscored holdout/sealed predictions'])
    artifacts = {Path('results/summary.json'): json_bytes(summary),
                 Path('docs/COMPLETED_EXPERIMENTS.md'): document(summaries, changes)}
    for name in summaries:
        artifacts[Path('results')/(name+'_case_changes.json')] = json_bytes(dict(summary=summaries[name], cases=changes[name]))
        artifacts[Path('results')/(name+'_case_changes.csv')] = csv_bytes(changes[name])
    for relative, data in artifacts.items():
        target = output_root / relative
        if verify_only:
            require(target.is_file() and target.read_bytes() == data, 'Published artifact differs: '+str(relative))
        else:
            target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(data)
    print(json.dumps({'mode':'verify-only' if verify_only else 'export','artifacts':len(artifacts),
                      'experiments':{k:{'total':v['total'],'baseline_correct':v['baseline_correct'],
                                        'variant_correct':v['variant_correct'],'coordinate_changed':v['coordinate_changed'],
                                        'change_categories':v['change_categories']} for k,v in summaries.items()}}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-root', dest='source_root', required=True, type=Path)
    parser.add_argument('--output-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    export(args.source_root, args.output_root, args.verify_only)
