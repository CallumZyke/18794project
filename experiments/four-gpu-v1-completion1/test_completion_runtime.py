"""Synthetic-only completion worker/controller tests; no real inference or data.

Module dependencies, model factories, CUDA, process launch, and process cleanup
are replaced before imports. All writes target new temporary directories.
"""
from contextlib import contextmanager, ExitStack
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


HERE = Path(__file__).resolve().parent
PREFIX_COUNTS = {'baseline_sealed_part0': 111, 'baseline_sealed_part1': 116,
                 'marginal_coverage_sealed_part0': 114, 'marginal_coverage_sealed_part1': 104}
MISSING = {'baseline_sealed_part0': 15, 'baseline_sealed_part1': 11,
           'marginal_coverage_sealed_part0': 12, 'marginal_coverage_sealed_part1': 23}


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


class RuntimeFixture(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.work = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.clock = 1500.0
        self.predicted_ids = []
        self.sequence = []
        self.calls = []
        self.rows = [{'id': 'v2-' + str(i), 'img_filename': '/synthetic/image/' + str(i),
                      'encoded_sha256': sha_bytes(str(i).encode()), 'instruction': 'synthetic target',
                      'platform': 'desktop', 'ui_type': 'text'} for i in range(253)]
        self.selection = {'sealed': self.rows}
        self.contract = {'winner': 'marginal_coverage', 'prefix_counts': dict(PREFIX_COUNTS),
                         'expected_missing_counts': dict(MISSING), 'extra_budget_gpu_seconds': 600,
                         'parent_preregistration_sha256': 'parent-prereg-sha', 'input_sha256': {},
                         'jobs': [{'phase': 'sealed', 'variant': variant, 'gpu': 2*index+part,
                                   'part': part, 'parts': 2}
                                  for index, variant in enumerate(('baseline', 'marginal_coverage')) for part in (0, 1)]}
        self.parent_payload = b'{"id":"cached-synthetic","started_at":1100,"finished_at":1101}\n'
        (self.work / 'inputs').mkdir()
        for prefix in PREFIX_COUNTS:
            path = 'inputs/' + prefix + '_predictions.jsonl'
            (self.work / path).write_bytes(self.parent_payload)
            self.contract['input_sha256'][path] = sha_bytes(self.parent_payload)
        self.prereg = {'extra_budget_gpu_seconds': 600, 'frozen_at_unix': 1400.0}
        (self.work / 'preregistration.json').write_text(json.dumps(self.prereg))
        self.runtime = ModuleType('runtime')
        self.runtime.WORK = self.work
        self.runtime.ROOT = Path('/synthetic/root')
        self.runtime.REPO = Path('/synthetic/repo')
        self.runtime.MODEL = Path('/synthetic/model')
        self.runtime.read = self.read
        self.runtime.write = self.write
        self.runtime.sha = self.sha
        self.runtime.verify_frozen = Mock(side_effect=lambda: dict(self.prereg))
        self.runtime.verify_sources = Mock(return_value={'synthetic_source': 'unchanged'})
        self.runtime.status = Mock()
        self.runtime.whitelist = lambda result: copy.deepcopy(result)
        self.merge = ModuleType('merge')
        self.merge.verify_parent_inputs = Mock(side_effect=lambda work: (self.contract, self.selection))
        self.merge.merge_all = Mock(side_effect=lambda work: self.sequence.append('merge'))
        self.process = ModuleType('process_control')
        self.process.ACTIVE_CHILDREN = {}
        self.process.stop_owned = Mock(side_effect=self.stop)
        self.process.live_group_members = Mock(return_value=[])
        self.core = ModuleType('controller_core')
        self.core.ComputeBudgetExceeded = type('ComputeBudgetExceeded', (RuntimeError,), {})
        self.core.run_jobs = Mock(side_effect=lambda jobs, budget: self.run_jobs(jobs, budget))
        self.variant = ModuleType('variants')
        @contextmanager
        def variant_context(upstream, variant):
            yield {'variant_id': variant, 'weights_changed': False}
        self.variant.variant_context = variant_context
        dependencies = {'runtime': self.runtime, 'merge': self.merge, 'process_control': self.process,
                        'controller_core': self.core, 'variants': self.variant}
        self.stack.enter_context(patch.dict(sys.modules, dependencies))
        self.infer = self.load('infer')
        self.controller = self.load('controller')
        for module in (self.infer, self.controller):
            self.stack.enter_context(patch.object(module, 'time', SimpleNamespace(time=self.now)))
        self.stack.enter_context(patch.object(self.controller.signal, 'signal'))
        self.stack.enter_context(patch.object(self.controller.os, 'killpg',
            side_effect=AssertionError('Real process signal attempted')))
        self.processes = []
        self.popen = self.stack.enter_context(patch.object(self.controller.subprocess, 'Popen', side_effect=self.spawn))
        self.stack.enter_context(patch.object(self.controller.traceback, 'print_exc'))

    def load(self, name):
        spec = importlib.util.spec_from_file_location('completion_synthetic_' + name, HERE / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def now(self):
        self.clock += .01
        return self.clock

    def read(self, name):
        return json.loads((self.work / name).read_text())

    def write(self, name, value, exclusive=True):
        with (self.work / name).open('x' if exclusive else 'w') as stream:
            json.dump(value, stream)

    def sha(self, path):
        if str(path).startswith('/synthetic/image/'):
            return sha_bytes(str(path).split('/')[-1].encode())
        return sha_bytes(Path(path).read_bytes())

    def stop(self, child):
        self.assertIs(self.process.ACTIVE_CHILDREN.get(child.pid), child)
        child.returncode = -15

    def spawn(self, command, **kwargs):
        self.calls.append((command, kwargs))
        child = SimpleNamespace(pid=900000 + len(self.processes), returncode=None,
                                wait=Mock(return_value=0))
        self.processes.append(child)
        return child

    def run_jobs(self, jobs, budget):
        self.sequence.append('inference')
        return 321.0

    def fake_model(self):
        model = SimpleNamespace(generate=Mock(return_value=None), eval=Mock())
        upstream = ModuleType('mvp_sspro_qwen3vl')
        upstream.Qwen3VLConfig = SimpleNamespace(from_pretrained=Mock(return_value=SimpleNamespace()))
        upstream.Qwen3VLForConditionalGeneration = SimpleNamespace(from_pretrained=Mock(return_value=model))
        upstream.AutoProcessor = SimpleNamespace(from_pretrained=Mock(return_value=object()))
        def process(data, selected_model, processor, base, device, **kwargs):
            self.predicted_ids.append(data['id'])
            self.assertEqual(kwargs, {'max_inferences': 2, 'consistency_threshold': 14})
            self.assertEqual(data['bbox'], [-1000000, -1000000, -999999, -999999])
            for _ in range(4):
                selected_model.generate()
            full = dict(point=[1, 1], output='synthetic', region=[0, 0, 10, 10], coverage=0, stage='full_image')
            crop1 = dict(full, point=[2, 2], coverage=10, stage='subimage_1')
            crop2 = dict(full, point=[2, 2], coverage=9, stage='subimage_2')
            return {'all_predictions': [full, crop1, crop2], 'groups': [[full], [crop1, crop2]],
                    'full_image_prediction': full, 'final_prediction': crop1}
        upstream.process_single_image = Mock(side_effect=process)
        torch = ModuleType('torch')
        torch.bfloat16 = 'synthetic-bfloat16'
        torch.cuda = SimpleNamespace(synchronize=Mock(), max_memory_allocated=Mock(return_value=100))
        self.stack.enter_context(patch.dict(sys.modules, {'mvp_sspro_qwen3vl': upstream, 'torch': torch}))
        return upstream, model

    def run_worker(self, variant='baseline', part=0, gpu=None):
        assigned = next(job['gpu'] for job in self.contract['jobs'] if job['variant'] == variant and job['part'] == part)
        argv = ['infer.py', '--phase', 'sealed', '--variant', variant, '--part', str(part), '--parts', '2']
        with patch.object(sys, 'argv', argv), patch.object(sys, 'path', list(sys.path)), \
                patch.dict(self.infer.os.environ, {'CUDA_VISIBLE_DEVICES': str(assigned if gpu is None else gpu)}):
            self.infer.main()

    def score_result(self, **changes):
        metric = dict(net_gain=5, exact_one_sided_p=.03125, variant_hits=240, full_hits=239,
                      crop_recoveries_when_full_wrong=1)
        metric.update(changes)
        return {'variants': {'marginal_coverage': metric}}

    def stub_score(self, **changes):
        def score():
            self.assertEqual(self.sequence, ['inference', 'merge'])
            self.sequence.append('score')
            metrics = self.score_result(**changes)
            # The real CPU scorer creates this frozen artifact before returning;
            # the controller binds its hash in confirmation_decision.json.
            self.write('sealed_batch_metrics.json', metrics)
            return metrics
        return self.stack.enter_context(patch.object(self.controller, 'score_complete', side_effect=score))

    def test_plan_all_four_suffixes_exact_61_without_mutation(self):
        before = copy.deepcopy((self.contract, self.selection))
        seen = {}
        for job in self.contract['jobs']:
            prefix, reused, missing = self.infer.plan_job(job['variant'], job['part'], 2, self.contract, self.selection)
            shard = self.rows[253*job['part']//2:253*(job['part']+1)//2]
            self.assertEqual(reused, PREFIX_COUNTS[prefix])
            self.assertEqual(missing, shard[reused:])
            self.assertEqual(len(missing), MISSING[prefix])
            seen[prefix] = len(missing)
        self.assertEqual(sum(seen.values()), 61)
        self.assertEqual((self.contract, self.selection), before)

    def test_plan_rejects_unregistered_arm_shard_and_changed_counts(self):
        for variant, part, parts in [('mean_head', 0, 2), ('baseline', 2, 2), ('baseline', 0, 1)]:
            with self.subTest(variant=variant, part=part, parts=parts), self.assertRaises(ValueError):
                self.infer.plan_job(variant, part, parts, self.contract, self.selection)
        self.contract['expected_missing_counts']['baseline_sealed_part0'] = 14
        with self.assertRaises(ValueError):
            self.infer.plan_job('baseline', 0, 2, self.contract, self.selection)

    def test_worker_infers_only_suffix_preserves_cache_and_new_time_calls(self):
        upstream, model = self.fake_model()
        self.run_worker()
        self.assertEqual(self.predicted_ids, ['v2-' + str(i) for i in range(111, 126)])
        freeze = self.read('baseline_sealed_part0_new_predictions_frozen.json')
        rows = [json.loads(line) for line in (self.work / 'baseline_sealed_part0_new_predictions.jsonl').read_text().splitlines()]
        self.assertEqual(freeze['count'], 15)
        self.assertEqual(freeze['model_generate_calls'], 60)
        self.assertEqual(freeze['reused_count'], 111)
        self.assertEqual(freeze['parent_cached_sha256'], sha_bytes(self.parent_payload))
        self.assertEqual([row['calls_cumulative'] for row in rows], list(range(4, 61, 4)))
        self.assertTrue(all(row['started_at'] >= self.prereg['frozen_at_unix'] for row in rows))
        self.assertTrue(all(row['job_prefix'] == 'baseline_sealed_part0_completion1' for row in rows))
        self.assertLessEqual(rows[0]['started_at'], freeze['first_generate_at'])
        self.assertLessEqual(freeze['first_generate_at'], rows[0]['finished_at'])
        for prefix in PREFIX_COUNTS:
            self.assertEqual((self.work / 'inputs' / (prefix + '_predictions.jsonl')).read_bytes(), self.parent_payload)
        self.assertFalse((self.work / 'baseline_sealed_part0_predictions.jsonl').exists())
        self.assertEqual(self.merge.verify_parent_inputs.call_count, 2)
        model_kwargs = upstream.Qwen3VLForConditionalGeneration.from_pretrained.call_args.kwargs
        self.assertEqual(model_kwargs['attn_implementation'], 'flash_attention_2')
        self.assertEqual(model_kwargs['device_map'], 'cuda:0')

    def test_worker_gpu_mismatch_prevents_model_load(self):
        upstream, _ = self.fake_model()
        with self.assertRaisesRegex(ValueError, 'GPU assignment'):
            self.run_worker(gpu=3)
        upstream.Qwen3VLForConditionalGeneration.from_pretrained.assert_not_called()
        self.assertFalse(self.predicted_ids)
        self.assertFalse((self.work / 'baseline_sealed_part0.claim').exists())

    def test_worker_parent_reverification_failure_produces_no_freeze(self):
        self.fake_model()
        self.merge.verify_parent_inputs.side_effect = [(self.contract, self.selection), ValueError('cached prefix changed')]
        with self.assertRaisesRegex(ValueError, 'cached prefix changed'):
            self.run_worker()
        self.assertFalse((self.work / 'baseline_sealed_part0_new_predictions_frozen.json').exists())

    def test_existing_worker_claim_prevents_repeated_inference(self):
        upstream, _ = self.fake_model()
        self.write('baseline_sealed_part0.claim', {'existing': True})
        with self.assertRaises(FileExistsError):
            self.run_worker()
        upstream.Qwen3VLForConditionalGeneration.from_pretrained.assert_not_called()
        self.assertFalse(self.predicted_ids)

    def test_controller_one600_budget_merge_then_cpu_score_no_pro(self):
        score = self.stub_score()
        self.controller.main()
        self.core.run_jobs.assert_called_once_with(self.contract['jobs'], 600)
        self.assertEqual(self.sequence, ['inference', 'merge', 'score'])
        result = self.read('worker_result.json')
        self.assertEqual(result['extra_gpu_seconds'], 321)
        self.assertEqual(result['parent_outcome'], 'budget_exhausted')
        self.assertEqual(result['status'], 'needs_pro_review')
        self.assertEqual(result['pro'], 'not_run')
        self.assertFalse(result['goal_achieved'])
        self.assertFalse(self.process.ACTIVE_CHILDREN)
        decision = self.read('confirmation_decision.json')
        self.assertEqual(decision['parent_prereg_sha256'], 'parent-prereg-sha')
        self.assertTrue(decision['pro_requires_separate_actual_implementation_freeze_and_audit'])

    def test_controller_budget_stop_never_merges_or_scores_and_does_not_add_parent_charge(self):
        score = self.stub_score()
        self.core.run_jobs.side_effect = self.core.ComputeBudgetExceeded('synthetic budget exhausted')
        (self.work / 'phase_compute.jsonl').write_text(json.dumps({'gpu_seconds': 590})+'\n')
        self.controller.main()
        self.merge.merge_all.assert_not_called()
        score.assert_not_called()
        result = self.read('worker_result.json')
        self.assertEqual(result['status'], 'budget_exhausted')
        self.assertEqual(result['extra_gpu_seconds'], 590)
        self.assertIsNone(result['sealed'])
        self.assertFalse((self.work / 'confirmation_decision.json').exists())
        self.assertFalse(self.process.ACTIVE_CHILDREN)

    def test_merge_failure_blocks_annotation_scoring(self):
        score = self.stub_score()
        self.merge.merge_all.side_effect = ValueError('incomplete suffix')
        self.controller.main()
        score.assert_not_called()
        self.assertEqual(self.read('worker_result.json')['status'], 'needs_review')
        self.assertFalse(self.process.ACTIVE_CHILDREN)

    def test_final_integrity_failure_cannot_keep_success_status(self):
        self.stub_score()
        self.runtime.verify_sources.side_effect = [
            {'synthetic_source': 'unchanged'}, ValueError('source changed after score')]
        self.controller.main()
        result = self.read('worker_result.json')
        self.assertEqual(result['status'], 'needs_review')
        self.assertEqual(result['error'], 'source changed after score')
        self.assertEqual(result['pro'], 'not_run')
        self.assertFalse(self.process.ACTIVE_CHILDREN)

    def test_controller_rejects_changed_budget_or_sample_scope_before_launch(self):
        self.contract['extra_budget_gpu_seconds'] = 601
        self.controller.main()
        self.core.run_jobs.assert_not_called()
        self.popen.assert_not_called()
        self.assertEqual(self.read('worker_result.json')['status'], 'needs_review')

    def test_controller_persistent_claim_prevents_duplicate_dispatch(self):
        self.write('execution.claim', {'existing': True})
        with self.assertRaises(FileExistsError):
            self.controller.main()
        self.core.run_jobs.assert_not_called()
        self.popen.assert_not_called()

    def test_confirmation_gate_boundaries_and_no_runner_up(self):
        metrics = self.score_result()['variants']['marginal_coverage']
        metrics['exact_one_sided_p'] = .05
        self.assertTrue(self.controller.confirmation_passes(metrics))
        for changes in ({'net_gain': 0}, {'exact_one_sided_p': .050001},
                        {'variant_hits': 238}, {'crop_recoveries_when_full_wrong': 0}):
            with self.subTest(changes=changes):
                self.assertFalse(self.controller.confirmation_passes(dict(metrics, **changes)))
        self.stub_score(exact_one_sided_p=.1)
        self.controller.main()
        self.core.run_jobs.assert_called_once()
        result = self.read('worker_result.json')
        self.assertEqual(result['status'], 'completed_confirmation_gate_failed')
        self.assertEqual(result['pro'], 'not_run')

    def test_score_process_is_separate_owned_bounded_and_cleaned(self):
        self.write('sealed_batch_metrics.json', self.score_result())
        self.assertEqual(self.controller.score_complete(), self.score_result())
        command, kwargs = self.calls[-1]
        self.assertEqual(Path(command[-1]).name, 'score_completion.py')
        self.assertTrue(kwargs['start_new_session'])
        self.processes[-1].wait.assert_called_once_with(timeout=120)
        self.process.stop_owned.assert_called_once_with(self.processes[-1])
        self.assertFalse(self.process.ACTIVE_CHILDREN)


class FrozenReuseTests(unittest.TestCase):
    def test_shared_runtime_and_method_sources_are_byte_identical_to_parent(self):
        parent = HERE.parent / 'four-gpu-v1'
        for copied, original in (('runtime.py', 'runtime.py'), ('process_control.py', 'process_control.py'),
                                 ('telemetry.py', 'telemetry.py'), ('variants.py', 'variants.py'),
                                 ('score.py', 'score.py'), ('controller_core.py', 'controller.py')):
            with self.subTest(copied=copied):
                self.assertEqual((HERE / copied).read_bytes(), (parent / original).read_bytes())


if __name__ == '__main__':
    unittest.main()
