"""纯合成矩阵，验证双开局聚合、失稳与首处分叉。"""

import csv
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from m5_report import episode, report


def fixture():
    traces = {}
    for s, i, order, start, m in product((11, 12), (71, 72), ('block', 'mix'), ('normal', 'weak'), 'BMAR'):
        d = [[2, 0], [4, -2]][s-11][i-71]
        gap = {'block': (2*d+2, -1), 'mix': (-1, 2)}[order][start == 'weak']
        cmd = np.zeros(200)
        cmd[10] = -12 + (gap if m in 'AR' else 0)
        t = np.arange(200)
        eligible = t >= 11
        triggered = (t >= 10) & (m in 'AR')
        if m == 'R' and i == 71:
            triggered[-1] = False
        estimated = eligible & triggered
        corrected = estimated | (eligible & (m == 'M'))
        obs = np.tile([1., 0., 0. if i == 71 else 2.], (200, 1))
        after = obs.copy()
        if i == 71:
            after[-1, 2] = 1.1
        traces[s, i, order, start, m] = dict(
            trajectory='synthetic', u=np.zeros(200), obs=obs, next_obs=after, reward_cmd=cmd, reward_env=cmd,
            eligible=eligible, triggered=triggered, estimated=estimated, corrected=corrected,
            model_gain=np.where(corrected, .8, 1.), gain=np.ones(200), monitor_ms=np.ones(200),
            latency_ms=np.ones(200), prediction_ms=np.zeros(200), fit_ms=estimated*.5)
    return traces


class TestM5Report(unittest.TestCase):
    def test_tables(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            traces = fixture()
            report(root, traces)

            def rows(table, **filters):
                with (root/f'{table}.csv').open(encoding='utf8') as f:
                    return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in filters.items())]

            self.assertEqual(len(rows('metrics')), 64*4)
            self.assertEqual(len(rows('failures')), 32)
            self.assertEqual(len(rows('paired')), 2*2*2*2*6*4)
            self.assertEqual([float(r['d']) for r in rows('t_components', period='all')], [2, 0, 4, -2])
            key = dict(order='block-mix', start='both', period='all', contrast='A-M')
            self.assertEqual([float(r['mean']) for r in rows('by_seed', **key)], [1, 1])
            total, = rows('pooled', **key)
            self.assertEqual([float(total[k]) for k in ('mean', 'median', 'positive', 'zero', 'negative')],
                             [1, 1, 2, 1, 1])
            self.assertEqual([float(r['mean']) for r in rows('leave_one_out', **key)], [1, 1, -1, 3])
            self.assertEqual(float(rows('pooled', **dict(key, period='0-9'))[0]['mean']), 0)
            self.assertEqual(float(rows('pooled', **dict(key, start='weak'))[0]['mean']), -3)
            group = dict(order='mix', start='both', train_seed='all', period='all')
            m, = rows('groups', method='M', **group)
            self.assertEqual([m[k] for k in ('low_excitation', 'corrected', 'estimated', 'fit_mean_ms')],
                             ['8', str(8*189), '0', ''])
            r, = rows('groups', method='R', **group)
            self.assertEqual([r[k] for k in ('successes', 'lost_after_hold', 'last50_all', 'fit_mean_ms')],
                             ['4', '4', '0', '0.5'])
            self.assertEqual(float(r['fit_total_ms']), .5*(8*189-4))
            self.assertEqual(len(rows('ra_overlap', identical='1')), 8)
            self.assertEqual(len(rows('ra_overlap', first_diff_t='199', first_u_diff_t='', same_steps='199')), 8)
            traces.popitem()
            with self.assertRaises(AssertionError):
                report(root, traces)

    def test_bottom_includes_last_state(self):
        z = next(iter(fixture().values()))
        z['obs'][:, :2] = z['next_obs'][:, :2] = [-1., .1]
        z['next_obs'][-1, 1] = -.1
        self.assertEqual([r['bottom_steps'] for r in episode(z)], [[200], [], [], [200]])
