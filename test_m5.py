"""用开发序列和短时真实单摆验收 E1。未访问探索初态。"""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import gymnasium as gym
import numpy as np

import experiment as ex
from adapt import signals
from m5 import METHODS, schedule
from test_adapt import LinearPE


class TestM5(unittest.TestCase):
    def test_schedules(self):
        a, b, c, d = schedule(11, 1100)
        for x, y in [(a, b), (c, d)]:
            self.assertEqual(x['bits'].count('1'), 100)
            self.assertEqual(x['bits'].count('0'), 100)
            self.assertEqual(y['bits'], ''.join('1' if v=='0' else '0' for v in x['bits']))
            for seq in (x,y):
                self.assertEqual(hashlib.sha256(seq['bits'].encode()).hexdigest(), seq['schedule_sha256'])
        self.assertEqual(a['bits'], ('1'*50+'0'*50)*2)
        self.assertEqual(c['bits'][:10], '1000111110')
        self.assertEqual(sum(i!=j for i,j in zip(c['bits'],c['bits'][1:])), 96)

    def test_fixed_mean(self):
        self.assertEqual(ex.fixed_mean([2.]*9), 1.)
        self.assertEqual(ex.fixed_mean([.25]*10), .8)
        self.assertEqual(ex.fixed_mean([.249]*10), 1.)
        self.assertEqual(ex.fixed_mean([0.]*10), 1.)

    def test_switch_after_action(self):
        # 真实 Pendulum-v1，改短时限；替身只用于世界模型，隐藏标签与 t=12 后的增益一起改变。
        c = ex.settings(11)
        c.update(steps=24, threshold_R=.01, render_seed=None, formal_entry=True, planner_seed=11)
        c['planner'].update(horizon=3, population=24, elites=4, iterations=2)
        m = dict(config=c, seeds=ex.seed_map(c), device='cpu', completed_episodes=0)
        make = gym.make
        traces = {}
        with TemporaryDirectory() as tmp, patch('experiment.gym.make', side_effect=lambda *a,**kw:
                                               make(*a, **kw, max_episode_steps=24)):
            root = Path(tmp)
            (root/'eval').mkdir()
            for method in METHODS:
                for label, bits in [('same','1'*24), ('changed','1'*12+'0'*12)]:
                    seq = dict(order=label, start=label, bits=bits, schedule_sha256=label)
                    z = ex.episode(root, m, LinearPE(), 'eval', 1100, method, 2000, schedule=seq)
                    traces[method,label] = z
                    np.testing.assert_array_equal(z['model_gain'][:10], 1.)
                    np.testing.assert_array_equal(z['u'][:10], traces['B','same']['u'][:10])
                    np.testing.assert_allclose(z['applied'], z['u']*z['gain'], atol=2e-7)
                    np.testing.assert_allclose(z['reward_env']-z['reward_cmd'],
                                               .001*(z['u']**2-z['applied']**2), atol=4e-6)
                    old = signals(z['next_obs'][:,2],z['omega_bounded'],z['u'])
                    for k in ('D','R','C','eligible'):
                        np.testing.assert_allclose(z[k], old[k])
                    if method=='M':
                        self.assertTrue(z['eligible'][10])
                        np.testing.assert_array_equal(z['model_gain'], np.where(z['eligible'],.8,1.))
                        self.assertFalse(z['estimated'].any() or z['fit_ms'].any())
                    if method=='R':
                        np.testing.assert_array_equal(z['triggered'], old['R']>c['threshold_R'])
                x, y = (traces[method,k] for k in ('same','changed'))
                for field in ('obs','u','model_gain','eligible','triggered','delta_mean'):
                    np.testing.assert_array_equal(x[field][:13], y[field][:13])
                self.assertFalse(np.array_equal(x['next_obs'][12],y['next_obs'][12]))
                self.assertEqual(y['gain'][12],.6)
