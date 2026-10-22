"""Synthetic controller tests: no models, datasets, real processes, or GPUs.

Every process launch, process-group operation, clock, and telemetry command is
replaced by a fake. All filesystem effects are confined to temporary directories.
"""
from contextlib import ExitStack
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    SPEC = importlib.util.spec_from_file_location('synthetic_controller_under_test', HERE / 'controller.py')
    controller = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(controller)
finally:
    sys.path.pop(0)


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = 0

    def monotonic(self):
        return self.now

    def time(self):
        return 1700000000 + self.now

    def sleep(self, seconds):
        self.sleeps += 1
        if self.sleeps > 5000:
            raise AssertionError('Synthetic controller loop did not terminate')
        self.now += seconds


class FakeProcess:
    def __init__(self, pid, clock, *, lifetime=.5, code=0, descendants=False, cleanup_delay=0):
        self.pid = pid
        self.clock = clock
        self.exit_at = clock.now + lifetime
        self.code = code
        self.returncode = None
        self.descendants = descendants
        self.cleanup_delay = cleanup_delay

    def poll(self):
        if self.returncode is None and self.clock.now >= self.exit_at:
            self.returncode = self.code
        return self.returncode

    def wait(self, timeout=None):
        return self.poll()


def metric(net=1, hits=183, full=182, losses=0, old=0, new=1):
    return {'net_gain': net, 'variant_hits': hits, 'full_hits': full, 'losses': losses,
            'by_dev_partition': {'old64': {'net_gain': old}, 'new128': {'net_gain': new}}}


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.work = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.clock = FakeClock()
        self.children = []
        self.launches = []
        self.stopped = []
        self.plans = []
        self.events = []
        self.cleanup_failure_pid = None
        self.calls = {variant: 768 for variant in controller.VARIANTS}
        self.stack.enter_context(patch.multiple(controller, WORK=self.work, time=self.clock,
                                               ACTIVE_CHILDREN={}, status=Mock(),
                                               journal=self.journal, stop_owned=self.stop,
                                               live_group_members=self.members,
                                               sha=lambda path: 'synthetic-sha256'))
        self.popen = self.stack.enter_context(patch.object(controller.subprocess, 'Popen', side_effect=self.spawn))
        self.external_command = self.stack.enter_context(patch.object(controller.subprocess, 'run',
            side_effect=AssertionError('Budget loop must not execute blocking telemetry')))
        self.stack.enter_context(patch.object(controller, 'read', side_effect=self.read))
        self.stack.enter_context(patch.object(controller, 'write', side_effect=self.write))
        # A test must never install a real signal handler or signal a real group.
        self.stack.enter_context(patch.object(controller.signal, 'signal'))
        self.stack.enter_context(patch.object(controller.os, 'killpg',
            side_effect=AssertionError('Real process-group signal attempted')))

    def journal(self, name, value):
        self.events.append((name, copy.deepcopy(value)))

    def read(self, name):
        suffix = '_dev_predictions_frozen.json'
        if name.endswith(suffix):
            return {'model_generate_calls': self.calls[name[:-len(suffix)]]}
        return json.loads((self.work / name).read_text())

    def write(self, name, value, exclusive=True):
        with (self.work / name).open('x' if exclusive else 'w') as stream:
            json.dump(value, stream)

    def spawn(self, command, **kwargs):
        self.launches.append((command, kwargs))
        plan = self.plans.pop(0) if self.plans else {}
        if isinstance(plan, BaseException):
            raise plan
        child = FakeProcess(900000 + len(self.children), self.clock, **plan)
        self.children.append(child)
        return child

    def members(self, pid):
        child = next((child for child in self.children if child.pid == pid), None)
        if child is None:
            return []
        if child.poll() is None:
            return [pid]
        return [pid + 100000] if child.descendants else []

    def stop(self, child):
        self.assertIs(controller.ACTIVE_CHILDREN.get(child.pid), child,
                      'Only explicitly registered owned children may be cleaned')
        self.stopped.append(child.pid)
        if child.pid == self.cleanup_failure_pid:
            raise RuntimeError('synthetic cleanup failure')
        if self.members(child.pid):
            self.clock.now += child.cleanup_delay
        child.returncode = child.returncode if child.returncode is not None else -15
        child.descendants = False

    def jobs(self, count=4):
        return [{'phase': 'dev', 'variant': variant, 'gpu': index, 'part': 0, 'parts': 1}
                for index, variant in enumerate(controller.VARIANTS[:count])]

    def phase_record(self):
        records = [event for name, event in self.events if name == 'phase_compute.jsonl']
        self.assertEqual(len(records), 1)
        return records[0]

    def test_choose_filters_each_gate_without_reading_candidate_calls(self):
        metrics = {'variants': {
            'marginal_coverage': metric(net=0, hits=182),
            'half_crop': metric(full=184),
            'mean_head': metric(old=-1, new=2)}}
        decision = controller.choose(metrics)
        self.assertFalse(decision['dev_gate_passed'])
        self.assertIsNone(decision['selected_variant'])
        self.assertEqual(decision['eligible_variants'], [])
        controller.read.assert_not_called()

    def test_choose_order_correct_then_losses_then_calls_then_fixed_id(self):
        metrics = {'variants': {variant: metric() for variant in controller.VARIANTS[1:]}}
        metrics['variants']['mean_head'] = metric(net=2, hits=184, losses=4)
        self.assertEqual(controller.choose(metrics)['selected_variant'], 'mean_head')
        metrics['variants']['mean_head'] = metric(losses=2)
        metrics['variants']['marginal_coverage']['losses'] = 1
        self.assertEqual(controller.choose(metrics)['selected_variant'], 'half_crop')
        metrics['variants'] = {variant: metric() for variant in controller.VARIANTS[1:]}
        self.calls['mean_head'] = 700
        self.assertEqual(controller.choose(metrics)['selected_variant'], 'mean_head')
        self.calls['mean_head'] = 768
        self.assertEqual(controller.choose(metrics)['selected_variant'], 'marginal_coverage')

    def test_success_one_launch_per_job_correct_gpu_and_lifetime_sum(self):
        self.plans = [{'lifetime': n} for n in (1, 2, 3, 4)]
        with patch.dict(controller.os.environ, {'RANK': '4', 'LOCAL_RANK': '2', 'WORLD_SIZE': '8'}):
            charge = controller.run_jobs(self.jobs(), 1000)
        self.assertEqual(len(self.launches), 4)
        self.assertAlmostEqual(charge, 10)
        self.assertEqual(self.phase_record()['gpu_seconds'], charge)
        self.assertFalse(controller.ACTIVE_CHILDREN)
        self.assertCountEqual(self.stopped, [child.pid for child in self.children])
        self.external_command.assert_not_called()
        for index, (_, kwargs) in enumerate(self.launches):
            self.assertTrue(kwargs['start_new_session'])
            self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], str(index))
            self.assertNotIn('RANK', kwargs['env'])
            self.assertNotIn('WORLD_SIZE', kwargs['env'])
            self.assertTrue(kwargs['stdout'].closed)

    def test_budget_without_cleanup_allowance_launches_nothing(self):
        with self.assertRaises(controller.ComputeBudgetExceeded):
            controller.run_jobs(self.jobs(), 79)
        self.popen.assert_not_called()
        self.assertFalse(self.events)

    def test_budget_exhaustion_cleans_all_and_records_complete_charge(self):
        self.plans = [{'lifetime': 1000, 'cleanup_delay': 1} for _ in range(4)]
        with self.assertRaises(controller.ComputeBudgetExceeded):
            controller.run_jobs(self.jobs(), 250)
        record = self.phase_record()
        self.assertLessEqual(record['gpu_seconds'], 250)
        self.assertGreater(record['gpu_seconds'], 0)
        self.assertEqual(len(record['jobs']), 4)
        self.assertCountEqual(self.stopped, [child.pid for child in self.children])
        self.assertFalse(controller.ACTIVE_CHILDREN)

    def test_cleanup_is_concurrent_and_reserve_covers_four_fifteen_second_groups(self):
        self.plans = [{'lifetime': 1000} for _ in range(4)]
        # Release only when all four cleanup calls have started. The barrier
        # action advances one shared wall clock by 15 seconds, modeling four
        # concurrent groups, rather than adding four serial waits.
        def advance_cleanup_time():
            self.clock.now += 15
        barrier = threading.Barrier(4, action=advance_cleanup_time)
        def concurrent_stop(child):
            barrier.wait(timeout=2)
            self.stop(child)
        with patch.object(controller, 'stop_owned', side_effect=concurrent_stop):
            with self.assertRaises(controller.ComputeBudgetExceeded):
                controller.run_jobs(self.jobs(), 250)
        self.assertEqual(len(self.stopped), 4)
        self.assertLessEqual(self.phase_record()['gpu_seconds'], 250)
        self.assertFalse(controller.ACTIVE_CHILDREN)

    def test_nonzero_exit_stops_other_jobs_without_relaunch(self):
        self.plans = [{'lifetime': .5, 'code': 7}] + [{'lifetime': 1000} for _ in range(3)]
        with self.assertRaisesRegex(RuntimeError, 'Inference job failed'):
            controller.run_jobs(self.jobs(), 1000)
        self.assertEqual(len(self.launches), 4)
        self.assertEqual(len(self.stopped), 4)
        self.assertFalse(controller.ACTIVE_CHILDREN)
        self.assertEqual(self.phase_record()['jobs'][0]['exit_code'], 7)

    def test_partial_launch_failure_cleans_started_jobs_and_closes_logs(self):
        self.plans = [{'lifetime': 1000}, OSError('synthetic launch failure')]
        with self.assertRaisesRegex(OSError, 'synthetic launch failure'):
            controller.run_jobs(self.jobs(), 1000)
        self.assertEqual(len(self.children), 1)
        self.assertEqual(self.stopped, [self.children[0].pid])
        self.assertFalse(controller.ACTIVE_CHILDREN)
        self.assertEqual(len(self.phase_record()['jobs']), 1)
        self.assertTrue(all(kwargs['stdout'].closed for _, kwargs in self.launches))

    def test_exited_leader_with_live_descendant_fails_and_charges_cleanup(self):
        self.plans = [{'lifetime': .5, 'descendants': True, 'cleanup_delay': 2}]
        with self.assertRaisesRegex(RuntimeError, 'active descendants'):
            controller.run_jobs(self.jobs(1), 1000)
        self.assertGreaterEqual(self.phase_record()['gpu_seconds'], 2.5)
        self.assertFalse(controller.ACTIVE_CHILDREN)
        self.assertFalse(self.children[0].descendants)

    def test_cleanup_failure_is_not_silently_successful_or_unregistered(self):
        self.cleanup_failure_pid = 900000
        self.plans = [{'lifetime': .5}]
        with self.assertRaisesRegex(RuntimeError, 'cleanup failed'):
            controller.run_jobs(self.jobs(1), 1000)
        self.assertIn(self.cleanup_failure_pid, controller.ACTIVE_CHILDREN)
        self.assertTrue(self.phase_record()['cleanup_errors'])

    def test_run_jobs_does_not_touch_non_job_owned_cpu_monitor(self):
        sentinel = object()
        controller.ACTIVE_CHILDREN[777777] = sentinel
        controller.run_jobs(self.jobs(1), 1000)
        self.assertIs(controller.ACTIVE_CHILDREN[777777], sentinel)
        self.assertNotIn(777777, self.stopped)

    def main_stubs(self, dev_pass=True, sealed_pass=True):
        metrics = {'variants': {variant: metric(net=1 if dev_pass else 0)
                               for variant in controller.VARIANTS[1:]}}
        sealed = {'variants': {'marginal_coverage': {
            'net_gain': 5, 'exact_one_sided_p': .03125 if sealed_pass else .1,
            'variant_hits': 240, 'full_hits': 239, 'crop_recoveries_when_full_wrong': 1}}}
        self.stack.enter_context(patch.object(controller, 'verify_frozen', return_value={}))
        self.stack.enter_context(patch.object(controller, 'verify_sources', return_value={}))
        jobs = self.stack.enter_context(patch.object(controller, 'run_jobs', side_effect=[100, 200]))
        merge = self.stack.enter_context(patch.object(controller, 'merge'))
        score = self.stack.enter_context(patch.object(controller, 'score_phase', side_effect=[metrics, sealed]))
        return jobs, merge, score

    def test_main_unique_winner_four_shards_remaining_budget_no_pro(self):
        jobs, merge, score = self.main_stubs()
        controller.main()
        self.assertEqual(jobs.call_count, 2)
        dev_jobs, dev_budget = jobs.call_args_list[0].args
        sealed_jobs, sealed_budget = jobs.call_args_list[1].args
        self.assertEqual(dev_budget, 3600)
        self.assertEqual(sealed_budget, 3500)
        self.assertEqual([job['variant'] for job in dev_jobs], controller.VARIANTS)
        self.assertEqual([(job['variant'], job['part'], job['parts'], job['gpu']) for job in sealed_jobs],
                         [('baseline', 0, 2, 0), ('baseline', 1, 2, 1),
                          ('marginal_coverage', 0, 2, 2), ('marginal_coverage', 1, 2, 3)])
        self.assertEqual(score.call_args_list[1].args, ('sealed', ['baseline', 'marginal_coverage']))
        result = self.read('worker_result.json')
        self.assertEqual(result['status'], 'needs_pro_review')
        self.assertEqual(result['pro'], 'not_run')
        self.assertFalse(result['goal_achieved'])
        self.assertFalse(controller.ACTIVE_CHILDREN)

    def test_dev_failure_stops_and_persistent_claim_prevents_second_dispatch(self):
        jobs, merge, score = self.main_stubs(dev_pass=False)
        controller.main()
        self.assertEqual(jobs.call_count, 1)
        self.assertEqual(score.call_count, 1)
        self.assertEqual(self.read('worker_result.json')['status'], 'completed_dev_gate_failed')
        with self.assertRaises(FileExistsError):
            controller.main()
        self.assertEqual(jobs.call_count, 1)

    def test_confirmation_failure_does_not_try_runner_up_or_pro(self):
        jobs, merge, score = self.main_stubs(sealed_pass=False)
        controller.main()
        self.assertEqual(jobs.call_count, 2)
        result = self.read('worker_result.json')
        self.assertEqual(result['status'], 'completed_confirmation_gate_failed')
        self.assertEqual(result['pro'], 'not_run')


if __name__ == '__main__':
    unittest.main()
