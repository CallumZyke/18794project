"""Score only both complete, frozen completion results; original score functions."""
from pathlib import Path
import json
import time
from merge import VARIANTS, WORK, require, sha, read, write_new, verify_merged
from score import load_selected_labels, score_records
ROOT=Path('/tmp/mvp-repro-20261021')


def score_completion(work=WORK, *, root=ROOT, runtime_guard=True):
    work=Path(work)
    context,plans,freezes=verify_merged(work,runtime_guard=runtime_guard)
    source_hashes=context['source']['source_sha256']
    if runtime_guard:
        import runtime
        require(runtime.verify_sources() == source_hashes,'Live source mismatch before scoring')
    require(not (work/'sealed_batch_metrics.json').exists() and not (work/'sealed_labels_and_scores.json').exists(),'Scoring output exists; no overwrite/retry')
    # Claim only after the all-variant completeness guard. A failed score may not
    # be rerun against a changed input, scorer, or newly chosen candidate.
    write_new(work/'scoring.claim',{'timestamp':time.time(),'prereg_sha256':context['prereg_sha256']})
    scoring_started=time.time();rows=context['selection']['sealed'];data=read(work/'data_source_contract.json')
    labels,annotation_hashes=load_selected_labels(Path(root),[r['id'] for r in rows],data['annotation_sha256'])
    aggregated={};audit_labels={}
    for variant in VARIANTS:
        metrics,audit=score_records(rows,plans[variant]['records'],labels,plans['baseline']['records'])
        old=plans[variant]['legacy_model_generate_calls_lower_bound'];new=plans[variant]['new_model_generate_calls_exact']
        metrics.update(legacy_model_generate_calls_lower_bound=old,new_model_generate_calls_exact=new,
            model_generate_calls_lower_bound=old+new,model_generate_calls_is_exact=False,
            model_generate_calls=old+new,generate_calls=old+new,
            generate_calls_by_job={p['prefix']:p['legacy_model_generate_calls_lower_bound'] for p in plans[variant]['provenance']},
            new_generate_calls_by_job={p['prefix']+'_completion1':p['new_model_generate_calls_exact'] for p in plans[variant]['provenance']},
            call_accounting_note='Legacy completed-record counters are a lower bound because interrupted calls may not be journaled; new suffix frozen generate calls are exact. model_generate_calls/generate_calls are combined lower bounds.')
        aggregated[variant]=metrics;audit_labels[variant]=audit
    # Revalidate every cached, suffix and merged hash after label scoring.
    after,after_plans,after_freezes=verify_merged(work,runtime_guard=runtime_guard)
    require(after['prereg_sha256'] == context['prereg_sha256'] and after_freezes == freezes,'Frozen completion inputs changed during scoring')
    if runtime_guard:
        import runtime
        require(runtime.verify_sources() == source_hashes,'Live source changed during scoring')
    batch=dict(phase='sealed',total=253,variants=aggregated,all_variants_complete=True,
        prereg_sha256=context['prereg_sha256'],selection_sha256=sha(work/'selection.json'),data_source_contract_sha256=sha(work/'data_source_contract.json'),
        prediction_artifacts={v:{'predictions_sha256':sha(work/(v+'_sealed_predictions.jsonl')),'freeze_sha256':sha(work/(v+'_sealed_predictions_frozen.json'))} for v in VARIANTS},
        prediction_frozen_at={v:freezes[v]['timestamp'] for v in VARIANTS},selection_decision_sha256=context['contract']['parent_selection_decision_sha256'],
        completion_parent_prereg_sha256=context['contract']['parent_preregistration_sha256'],completion_contract_sha256=sha(work/'completion_contract.json'),
        completion_provenance={v:plans[v]['provenance'] for v in VARIANTS},
        annotation_sha256=annotation_hashes,original_source_sha256=source_hashes,runtime_guard_verified=runtime_guard,
        scoring_started_at=scoring_started,timestamp=time.time(),full_coverage=True,errors=[],
        selection_rule_changed=False,confirmation_gate_changed=False,cached_prediction_bytes_preserved=True)
    write_new(work/'sealed_labels_and_scores.json',dict(phase='sealed',ids=[r['id'] for r in rows],variants=audit_labels))
    write_new(work/'sealed_batch_metrics.json',batch)
    return batch


if __name__=='__main__':
    print(json.dumps(score_completion(),ensure_ascii=False))
