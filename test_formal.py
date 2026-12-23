"""用虚拟种子检查配对矩阵，不接触正式训练或环境。"""

import unittest
from collections import Counter

from formal import identity, matrix, settings, stream_map


class TestFormal(unittest.TestCase):
    def test_locked_counts_and_streams(self):
        models = (21, 22, 23, 24, 25)
        resets, cal = range(61, 69), range(71, 81)
        plan, jobs, later, reuse = matrix(models, resets, cal, 'cpu')
        self.assertEqual(Counter(r['phase'] for r in jobs),
                         dict(train=50, early=60, calibration=50, eval=160))
        self.assertEqual((len(jobs)*200, len(later)*200, len(reuse)), (64000, 104000, 80))
        self.assertEqual(len(set(map(identity, jobs + later))), len(jobs + later))
        self.assertEqual(Counter(r['method'] for r in reuse), {'K': 40, 'F': 40})
        self.assertEqual(Counter((r['gain'], r['method']) for r in jobs if r['phase']=='eval'),
                         {(1., 'U'):40, (1., 'B'):40, (.8, 'B'):40, (.6, 'B'):40})
        for i, s in enumerate(models):
            other = models[(i+1) % len(models)]
            second = plan['second_streams'][str(s)]
            self.assertEqual(second['planner_seed'], other)
            seeds = plan['streams'][str(s)]
            swapped = stream_map(plan['configs'][str(s)], other)
            for key in ('train', 'random', 'init', 'bootstrap'):
                self.assertEqual(swapped[key], seeds[key])
            for r in resets:
                key = str(r)
                expected = plan['streams'][str(other)]['cem_assignment_noise'][key]
                self.assertEqual(second['cem_assignment_noise'][key], expected)
                self.assertNotEqual(seeds['cem_assignment_noise'][key], expected)
            for r in [*seeds['train'], *cal]:
                self.assertEqual(swapped['cem_assignment_noise'][str(r)], seeds['cem_assignment_noise'][str(r)])

    def test_disjoint(self):
        for models, resets, cal in [((11, 11), [71], [72]), ((11,12), [71], [71])]:
            with self.assertRaises(AssertionError):
                matrix(models, resets, cal, 'cpu')
        c = settings(11, [71], [72], 'cpu')
        c['eval_seeds'] = stream_map(c, 11)['train'][:1]
        with self.assertRaises(AssertionError):
            stream_map(c, 11)
