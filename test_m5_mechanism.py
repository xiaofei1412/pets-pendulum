"""仅用合成轨迹与线性替身检查 M5-E1 离线口径。"""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from m5_mechanism import diagnose, first_three, replay_b, segments
from test_adapt import LinearPE


def synthetic(gain):
    n = len(gain)
    return dict(obs=np.tile([1., 0., 0.], (n, 1)), next_obs=np.tile([1., 0., .5], (n, 1)),
                gain=gain, model_gain=np.ones(n), u=np.ones(n),
                omega_bounded=np.tile(np.arange(-1., 4.), (n, 1)), eligible=np.arange(n) >= 10,
                triggered=np.zeros(n, bool), estimated=np.zeros(n, bool), corrected=np.zeros(n, bool))


class TestMechanism(unittest.TestCase):
    def test_replay(self):
        z = synthetic(np.ones(22))
        z['obs'][10, 2] = 7.5
        z['omega_bounded'][10] = [6.5, 7.5, 8., 8., 8.]
        z['u'][11:] = 0.
        data = dict(replay_b(LinearPE(), z, .5))
        for d in data.values():
            np.testing.assert_array_equal(d['b_h'][:10], np.ones(10))
            self.assertFalse(d['b_eligible'][21])
            self.assertEqual(d['b_h'][21], 1.)
        # t=10 恰好等于报警阈值，t=10 的大误差只能改变 t=11 以后的判断。
        self.assertFalse(data['R']['b_triggered'][10])
        self.assertTrue(data['R']['b_triggered'][11])
        self.assertFalse(data['M']['b_estimated'].any())
        for m, h, pred in [('B', 1., 7.6), ('M', .8, 7.52), ('A', .5, 7.4), ('R', 1., 7.6)]:
            self.assertEqual(data[m]['b_h'][10], h)
            self.assertAlmostEqual(data[m]['b_pred'][10], pred, places=6)

    def test_time_since_switch(self):
        _, labels = segments(np.r_[1., 1., np.full(11, .6), 1., .6], 'mix')
        self.assertEqual(labels['bucket'].tolist(), ['pre', 'pre', '0'] + ['1-9']*9 + ['10+', '0', '0'])
        self.assertEqual(labels['age'][[0, 2, 12, 13, 14]].tolist(), ['', '0', '10', '0', '0'])
        self.assertEqual(first_three(np.r_[.051, .65-.6, .65-.6, .65-.6]), 1)
        self.assertIsNone(first_three(np.r_[.4, .4, .0, .0]))

    def test_tables(self):
        traces = {}
        for order, gain in [('block', np.repeat([1., .6, 1., .6], 50)), ('mix', np.tile([1., .6], 100))]:
            for method in 'BMAR':
                z = synthetic(gain)
                if method == 'A':
                    z['model_gain'][98:100] = .6
                    z['corrected'][98:100] = True
                    z['next_obs'][50, 2] = 2.
                traces[11, 1100, order, 'normal', method] = z
        with TemporaryDirectory() as folder:
            root = Path(folder)
            diagnose(root, traces, {11: LinearPE()}, {'11': {'R': .5}})

            def read(name):
                with (root/f'{name}.csv').open(encoding='utf8') as f:
                    return [r for r in csv.DictReader(f) if r['method'] == 'A']

            self.assertEqual(len(read('mechanism_steps')), 400)
            self.assertEqual([r['delay'] for r in read('delays')], ['', '0', ''])
            self.assertEqual([r['missed'] for r in read('delay_summary')], ['2', '0'])
            mix = {r['bucket']: r for r in read('mechanism') if r['order'] == 'mix'}
            self.assertEqual((mix['0']['steps'], mix['0']['b_steps']), ('199', '190'))
            self.assertEqual((mix['pre']['steps'], mix['pre']['b_mae']), ('1', ''))
            self.assertEqual((mix['10+']['steps'], mix['10+']['stable_rate']), ('0', ''))
            weak = {r['bucket']: r for r in read('mechanism') if r['direction'] == 'normal_to_weak'}
            self.assertEqual((weak['0']['stable_rate'], weak['10-49']['corrected']), ('0.5', '2'))
