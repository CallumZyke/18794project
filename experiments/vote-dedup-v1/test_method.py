"""Synthetic structural checks; never import or inspect benchmark labels."""
import unittest
from method import iou, select


def case(regions, points, coverages=None, grouping=None):
    coverages = coverages or [0, 8, 9]
    stages = ['full_image', 'subimage_1', 'subimage_2']
    candidates = [dict(stage=s, region=r, point=p, coverage=c, output=f'({p[0]}, {p[1]})')
                  for s, r, p, c in zip(stages, regions, points, coverages)]
    grouping = grouping or [[1, 2], [0]]
    groups = [[candidates[i] for i in group] for group in grouping]
    return dict(all_predictions=candidates, groups=groups, full_image_prediction=candidates[0],
                final_prediction=candidates[2].copy())


class Checks(unittest.TestCase):
    def test_correlation_discount_and_boundary(self):
        full = [0, 0, 200, 100]
        # These two crops have IoU exactly 0.5: equality is included.
        b = case([full, [0, 0, 60, 60], [20, 0, 80, 60]], [[150, 50], [30, 20], [31, 20]])
        self.assertEqual(iou(b['all_predictions'][1]['region'], b['all_predictions'][2]['region']), 0.5)
        self.assertEqual(select(b)['point'], [150, 50])
        b['all_predictions'][2]['region'] = [21, 0, 81, 60]
        self.assertEqual(select(b)['point'], [31, 20])

    def test_disjoint_crop_consensus_preserved(self):
        b = case([[0, 0, 200, 100], [0, 0, 60, 60], [100, 0, 160, 60]],
                 [[180, 80], [70, 20], [71, 20]])
        self.assertEqual(select(b)['group_votes'], [2, 1])
        self.assertEqual(select(b)['point'], [71, 20])

    def test_agreement_retains_upstream_coverage_and_invalid_full_falls_back(self):
        b = case([[0, 0, 200, 100], [0, 0, 60, 60], [0, 0, 60, 60]],
                 [[20, 20], [21, 20], [22, 20]], grouping=[[0, 1, 2]])
        self.assertEqual(select(b)['point'], [22, 20])
        b['full_image_prediction']['output'] = '(20.1, 20)'
        self.assertEqual(select(b)['reason'], 'original_fallback')


if __name__ == '__main__':
    unittest.main()
