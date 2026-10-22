"""One bounded, explicitly authorized completion of a single sealed candidate."""
import fcntl
import os
import signal
import subprocess
import time
import traceback
from runtime import ROOT, WORK, read, write, sha, verify_frozen, verify_sources, status
from process_control import ACTIVE_CHILDREN, stop_owned, live_group_members
from controller_core import run_jobs, ComputeBudgetExceeded
from merge import verify_parent_inputs, merge_all
PYTHON = str(ROOT/'venv/bin/python')


def confirmation_passes(m):
    return (m['net_gain'] > 0 and m['exact_one_sided_p'] <= .05
            and m['variant_hits'] >= m['full_hits'] and m['crop_recoveries_when_full_wrong'] > 0)


def score_complete():
    cmd = [PYTHON, '-B', str(WORK/'score_completion.py')]
    with (WORK/'sealed_scoring.log').open('x') as log:
        child = subprocess.Popen(cmd, cwd=WORK, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        ACTIVE_CHILDREN[child.pid] = child
        try:
            if child.wait(timeout=120):
                raise RuntimeError('Complete confirmation scoring failed')
        finally:
            stop_owned(child)
            ACTIVE_CHILDREN.pop(child.pid, None)
    return read('sealed_batch_metrics.json')


def main():
    def interrupt(sig, frame):
        raise RuntimeError('Completion controller interrupted '+str(sig))
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    lock = (WORK/'controller.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    write('execution.claim', {'pid': os.getpid(), 'time': time.time()})
    started = time.time()
    result = {'status': 'needs_review', 'started_at': started, 'extra_gpu_seconds': 0,
              'sealed': None, 'pro': 'not_run', 'goal_achieved': False, 'parent_outcome': 'budget_exhausted'}
    try:
        prereg = verify_frozen()
        verify_sources()
        contract, selection = verify_parent_inputs(WORK)
        if prereg['extra_budget_gpu_seconds'] != 600 or contract['extra_budget_gpu_seconds'] != 600:
            raise ValueError('Completion budget does not match user authorization')
        if sum(contract['expected_missing_counts'].values()) != 61:
            raise ValueError('Only61 frozen missing evaluations authorized')
        monitor = subprocess.Popen([PYTHON, '-B', str(WORK/'telemetry.py')], cwd=WORK,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, start_new_session=True)
        ACTIVE_CHILDREN[monitor.pid] = monitor
        result['extra_gpu_seconds'] = run_jobs(contract['jobs'], 600)
        # This validates both complete253 outputs and freezes them before the
        # only annotation-reading process can be started.
        merge_all(WORK)
        result['sealed'] = score_complete()
        winner = contract['winner']
        metrics = result['sealed']['variants'][winner]
        passed = confirmation_passes(metrics)
        write('confirmation_decision.json', {
            'passed': passed, 'winner': winner, 'prereg_sha256': sha(WORK/'preregistration.json'),
            'parent_prereg_sha256': contract['parent_preregistration_sha256'],
            'sealed_batch_metrics_sha256': sha(WORK/'sealed_batch_metrics.json'), 'timestamp': time.time(),
            'pro_requires_separate_actual_implementation_freeze_and_audit': True})
        result['status'] = 'needs_pro_review' if passed else 'completed_confirmation_gate_failed'
        verify_frozen()
        verify_sources()
        verify_parent_inputs(WORK)
    except ComputeBudgetExceeded as error:
        result.update(status='budget_exhausted', error=str(error))
    except BaseException as error:
        result.update(status='needs_review', error=str(error))
        traceback.print_exc()
    finally:
        cleanup = []
        for child in list(ACTIVE_CHILDREN.values()):
            try:
                stop_owned(child)
                ACTIVE_CHILDREN.pop(child.pid, None)
            except Exception as error:
                cleanup.append(str(error))
        if cleanup:
            result.update(status='needs_review', cleanup_errors=cleanup)
        if (WORK/'phase_compute.jsonl').exists():
            import json
            result['extra_gpu_seconds'] = sum(json.loads(line)['gpu_seconds']
                for line in (WORK/'phase_compute.jsonl').read_text().splitlines())
        result.update(finished_at=time.time(), wall_seconds=time.time()-started,
                      active_pids=[pid for child in ACTIVE_CHILDREN.values() for pid in live_group_members(child.pid)],
                      prereg_sha256=sha(WORK/'preregistration.json'))
        write('worker_result.json', result)
        status(result['status'], active_pids=result['active_pids'], extra_gpu_seconds=result['extra_gpu_seconds'],
               error=result.get('error'))


if __name__ == '__main__':
    main()
