"""Synthetic-only score tests; never access real annotations or model weights."""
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

import score


def sample(index, baseline_point, variant_point, full_point, bbox=(10, 20, 10, 10)):
    identity = 'v2-' + str(index)
    row = dict(id=identity, source_index=index, instruction='synthetic ' + str(index), source_filename='synthetic-' + str(index) + '.png')
    points = [full_point, baseline_point, variant_point]
    candidates = [dict(point=list(p), stage='full_image' if n == 0 else 'subimage_' + str(n)) for n, p in enumerate(points)]
    baseline = dict(all_predictions=candidates, groups=[candidates], full_image_prediction=candidates[0], final_prediction=candidates[1])
    prediction = dict(id=identity, baseline=baseline, variant=dict(point=list(variant_point), reason='synthetic'), baseline_call_started_at=1.0, prediction_finished_at=2.0)
    label = dict(img_filename=row['source_filename'], instruction=row['instruction'], bbox=list(bbox))
    return row, prediction, label


class ScoreTests(unittest.TestCase):
    def test_inclusive_xywh_boundaries_and_paired_counts(self):
        examples = [
            sample(0, (0, 0), (10, 20), (0, 0)),  # gain and crop recovery
            sample(1, (20, 30), (0, 0), (20, 30)),  # loss, inclusive bottom/right
            sample(2, (0, 0), (20, 30), (20, 30)),  # changed to full, gain
            sample(3, (10, 20), (10, 20), (10, 20)),
        ]
        metrics, labels = score.score_records([x[0] for x in examples], [x[1] for x in examples], {x[0]['id']: x[2] for x in examples})
        self.assertEqual((metrics['baseline_hits'], metrics['variant_hits'], metrics['full_hits']), (2, 3, 3))
        self.assertEqual((metrics['gains'], metrics['losses']), (2, 1))
        self.assertEqual((metrics['gains_vs_full'], metrics['losses_vs_full']), (1, 1))
        self.assertEqual(metrics['exact_one_sided_p'], 0.5)
        self.assertEqual(metrics['full_point_adoption_count'], 2)
        self.assertEqual(metrics['changed_from_baseline_to_full_count'], 1)
        self.assertEqual(metrics['crop_recoveries_when_full_wrong'], 1)
        self.assertEqual(labels[1]['bbox_xyxy'], [10, 20, 20, 30])

    def test_exact_one_sided_p(self):
        for gains, losses, expected in [(0, 0, 1), (0, 3, 1), (3, 0, 0.125), (1, 1, 0.75), (5, 0, 0.03125)]:
            with self.subTest(gains=gains, losses=losses):
                self.assertEqual(score.exact_one_sided_p(gains, losses), expected)
        for counts in [(-1, 0), (1.5, 0), (True, 0)]:
            with self.assertRaises(ValueError): score.exact_one_sided_p(*counts)

    def test_missing_duplicate_reordered_and_nonoriginal_points_fail(self):
        a = sample(0, (10, 20), (10, 20), (0, 0))
        b = sample(1, (10, 20), (10, 20), (0, 0))
        rows = [a[0], b[0]]
        labels = {a[0]['id']: a[2], b[0]['id']: b[2]}
        for predictions in [[a[1]], [a[1], a[1]], [b[1], a[1]]]:
            with self.assertRaises(ValueError): score.score_records(rows, predictions, labels)
        for point in [[999, 999], [float('nan'), 20], [True, 20], [1]]:
            changed = copy.deepcopy(a[1]); changed['variant']['point'] = point
            with self.assertRaises(ValueError): score.score_records([a[0]], [changed], labels)

    def test_identity_mismatch_and_bad_boxes_fail(self):
        row, prediction, label = sample(0, (10, 20), (10, 20), (0, 0))
        for key, value in [('instruction', 'other'), ('img_filename', 'other.png'), ('bbox', [10, 20, 0, 10]), ('bbox', [10, 20, float('inf'), 10])]:
            altered = dict(label); altered[key] = value
            with self.assertRaises(ValueError): score.score_records([row], [prediction], {row['id']: altered})
        changed = dict(row, source_index=1)
        with self.assertRaises(ValueError): score.score_records([changed], [prediction], {row['id']: label})

    def test_unselected_label_is_not_inspected(self):
        row, prediction, label = sample(0, (10, 20), (10, 20), (0, 0))
        metrics, labels = score.score_records([row], [prediction], {row['id']: label, 'v2-999': object()})
        self.assertEqual(metrics['total'], 1)
        self.assertEqual([x['id'] for x in labels], ['v2-0'])

    def make_io_fixture(self, root):
        work = root / 'work'; work.mkdir()
        first = sample(0, (0, 0), (10, 20), (0, 0))
        second = sample(1, (10, 20), (10, 20), (0, 0))
        (work / 'selection.json').write_text(json.dumps({'screen': [first[0]], 'sealed': [second[0]]}))
        journal = (json.dumps(first[1]) + '\n').encode()
        (work / 'screen_predictions.jsonl').write_bytes(journal)
        download = root / 'development/screenspot-v2-v1/download'; download.mkdir(parents=True)
        (download / 'screenspot_desktop_v2.json').write_text(json.dumps([first[2], first[2]]))
        (download / 'screenspot_web_v2.json').write_text(json.dumps([second[2]]))
        data_contract = dict(repo='synthetic', revision='synthetic-revision', pool_manifest_sha256='synthetic', annotation_sha256={name: hashlib.sha256((download / name).read_bytes()).hexdigest() for name in ('screenspot_desktop_v2.json', 'screenspot_web_v2.json')})
        data_contract_bytes = json.dumps(data_contract).encode()
        (work / 'data_source_contract.json').write_bytes(data_contract_bytes)
        preregistration_bytes = json.dumps(dict(implementation_sha256={'data_source_contract.json': hashlib.sha256(data_contract_bytes).hexdigest()}, development_dataset_revision='synthetic-revision')).encode()
        (work / 'preregistration.json').write_bytes(preregistration_bytes)
        (work / 'screen_predictions_frozen.json').write_text(json.dumps(dict(sha256=hashlib.sha256(journal).hexdigest(), count=1, timestamp=time.time() - 1, preregistration_sha256=hashlib.sha256(preregistration_bytes).hexdigest())))
        return work, first, second

    def test_io_deduplicates_source_order_and_writes_only_screen(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); work, first, second = self.make_io_fixture(root)
            contract = json.loads((work / 'data_source_contract.json').read_text())
            selected, _ = score._load_selected_labels(root, ['v2-1'], contract['annotation_sha256'])
            self.assertEqual(selected['v2-1']['img_filename'], second[2]['img_filename'])
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture): metrics = score.run_score('screen', work, root, runtime_guard=False)
            self.assertEqual(metrics['variant_hits'], 1)
            saved = json.loads((work / 'screen_labels_and_scores.json').read_text())
            self.assertEqual([x['id'] for x in saved], ['v2-0'])
            self.assertFalse((work / 'sealed_labels_and_scores.json').exists())
            self.assertNotIn(second[2]['instruction'], capture.getvalue())
            self.assertNotIn(second[2]['img_filename'], (work / 'screen_labels_and_scores.json').read_text())
            self.assertIn('screenspot_web_v2.json', metrics['source_sha256'])
            with self.assertRaises(ValueError): score.run_score('screen', work, root, runtime_guard=False)

    def test_bad_hash_count_or_membership_fails_before_label_access(self):
        for issue in ('hash', 'count', 'membership', 'timestamp', 'preregistration', 'missing_time', 'nonfinite_time', 'reversed_time', 'post_freeze_time'):
            with self.subTest(issue=issue), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); work, first, _ = self.make_io_fixture(root)
                frozen_path = work / 'screen_predictions_frozen.json'
                frozen = json.loads(frozen_path.read_text())
                if issue == 'hash': frozen['sha256'] = '0' * 64
                if issue == 'count': frozen['count'] = 2
                if issue == 'timestamp': frozen['timestamp'] = time.time() + 10000
                if issue == 'preregistration': frozen['preregistration_sha256'] = '0' * 64
                if issue in ('membership', 'missing_time', 'nonfinite_time', 'reversed_time', 'post_freeze_time'):
                    if issue == 'membership': first[1]['variant']['point'] = [999, 999]
                    if issue == 'missing_time': del first[1]['baseline_call_started_at']
                    if issue == 'nonfinite_time': first[1]['prediction_finished_at'] = float('nan')
                    if issue == 'reversed_time': first[1]['baseline_call_started_at'] = 3.0
                    if issue == 'post_freeze_time': first[1]['prediction_finished_at'] = frozen['timestamp'] + 1
                    journal = (json.dumps(first[1]) + '\n').encode()
                    (work / 'screen_predictions.jsonl').write_bytes(journal)
                    frozen['sha256'] = hashlib.sha256(journal).hexdigest()
                frozen_path.write_text(json.dumps(frozen))
                with patch.object(score, '_load_selected_labels', side_effect=AssertionError('Labels accessed before validation')) as load:
                    with self.assertRaises(ValueError): score.run_score('screen', work, root, runtime_guard=False)
                    load.assert_not_called()
                self.assertFalse((work / 'screen_metrics.json').exists())
                self.assertFalse((work / 'screen_labels_and_scores.json').exists())

    def test_annotation_hash_mismatch_rejects_before_any_label_json_parse(self):
        for bad_name in ('screenspot_desktop_v2.json', 'screenspot_web_v2.json'):
            with self.subTest(file=bad_name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); work, _, _ = self.make_io_fixture(root)
                contract = json.loads((work / 'data_source_contract.json').read_text())
                (root / 'development/screenspot-v2-v1/download' / bad_name).write_text('invalid changed annotation bytes')
                with patch.object(score.json, 'loads', side_effect=AssertionError('Parsed labels before byte hashes passed')) as parse:
                    with self.assertRaisesRegex(ValueError, 'annotation SHA256 mismatch'):
                        score._load_selected_labels(root, ['v2-0'], contract['annotation_sha256'])
                    parse.assert_not_called()

    def test_production_default_verifies_runtime_before_label_access(self):
        import runtime
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); work, _, _ = self.make_io_fixture(root)
            preregistration = json.loads((work / 'preregistration.json').read_text())
            with patch.object(runtime, 'verify_frozen', return_value=preregistration) as frozen, patch.object(runtime, 'verify_sources', return_value={'synthetic.py': 'synthetic'}) as sources, contextlib.redirect_stdout(io.StringIO()):
                metrics = score.run_score('screen', work, root)
            frozen.assert_called_once_with(); sources.assert_called_once_with()
            self.assertTrue(metrics['runtime_guard_verified'])
            self.assertEqual(metrics['original_source_sha256'], {'synthetic.py': 'synthetic'})
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); work, _, _ = self.make_io_fixture(root)
            with patch.object(runtime, 'verify_frozen', side_effect=ValueError('changed frozen files')), patch.object(runtime, 'verify_sources') as sources, patch.object(score, '_load_selected_labels') as labels:
                with self.assertRaisesRegex(ValueError, 'changed frozen files'): score.run_score('screen', work, root)
                sources.assert_not_called(); labels.assert_not_called()


if __name__ == '__main__':
    unittest.main()
