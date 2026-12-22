"""M2b 接口自检。只用已知分布与合成观测，不调用 Pendulum。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch

from adapt import GRID, Monitor, fit, predictions, signals
from experiment import episode, seed_map, settings
from planner import Config, ExpectedMPC


class LinearPE(torch.nn.Module):
    """五个成员的 Δω 均值分别为 u−2 至 u+2，方差非零。"""
    members = 5

    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.arange(-2., 3.)[:, None], requires_grad=False)

    def predict(self, x):
        u = x[..., 3]
        mean = torch.stack((torch.zeros_like(u), u + self.offset), dim=-1)
        return mean, torch.ones_like(mean)


class Replay(gym.Env):
    """两次回放在决策 t=10 前的观测完全相同，随后分叉。"""
    def __init__(self, future):
        self.future = future

    def reset(self, *, seed=None, options=None):
        self.t, self.omega = 0, 3.
        return np.array([1., 0., self.omega]), {}

    def step(self, action):
        raw = -0.1 * self.omega**2 - 0.001 * float(action[0])**2
        self.t += 1
        if self.t > 10:
            self.omega = self.future
        return np.array([1., 0., self.omega]), raw, False, self.t == 20, {}


class TestAdapt(unittest.TestCase):
    def test_signals_use_only_completed_steps(self):
        y, u, bounded = np.zeros(12), np.zeros(12), np.zeros((12, 5))
        bounded[0] = np.arange(-2, 3)
        bounded[10] = 2 * bounded[0]
        y[[0, 10]], u[[0, 10]] = [-1., 3.], [1., -2.]
        s = signals(y, bounded, u)
        np.testing.assert_allclose(s['residual'], y)
        np.testing.assert_allclose(s['e'], abs(y))
        np.testing.assert_allclose(s['d'], bounded.std(axis=1))
        for key, sums in [('D', [2, 8]), ('R', [1, 9]), ('C', [1, 4])]:
            self.assertTrue(np.isnan(s[key][:10]).all())
            np.testing.assert_allclose(s[key][10:], np.sqrt(np.array(sums) / 10))
        np.testing.assert_array_equal(s['eligible'], [False] * 10 + [True] * 2)

    def test_fit_history_and_tie(self):
        np.testing.assert_allclose(GRID, np.linspace(1., 0.5, 11))
        errors = np.zeros((12, 11))
        errors[0], errors[10], errors[11] = GRID - 0.8, GRID - 0.6, 50 * (GRID - 1)
        np.testing.assert_allclose(fit(errors), [0.8, 0.6])
        # h=1 的均方误差与 h=0.5 的正则项均为 0.00025。
        tie = np.ones((11, 11))
        tie[:, [0, -1]] = 0
        tie[:2, 0] = [0.03, 0.04]
        np.testing.assert_allclose(fit(tie), [1.])
        tie[1, 0] = 0.041
        np.testing.assert_allclose(fit(tie), [0.5])

    def test_threshold_excitation_and_reset(self):
        obs = np.array([1., 0., 0.])
        for method, u, threshold, triggered, eligible in [
                ('R', 0.25, 0.25, False, True), ('R', 0.25, 0.24, True, True),
                ('R', 0.125, 0.1, True, False), ('A', 0.25, 1., True, True)]:
            monitor = Monitor(LinearPE(), method, threshold)
            for _ in range(10):
                cold = monitor.decision()
                self.assertFalse(cold['triggered'] or cold['eligible'] or cold['estimated'])
                self.assertEqual(cold['model_gain'], 1.)
                monitor.observe(obs, u, obs, np.arange(-2, 3) + u)
            d = monitor.decision()
            self.assertEqual((d['triggered'], d['eligible']), (triggered, eligible))
            self.assertEqual(d['estimated'], triggered and eligible)
            self.assertEqual(d['corrected'], d['estimated'])
            self.assertAlmostEqual(d['model_gain'], 0.5 if d['estimated'] else 1.)

    def test_clip_members_before_averaging(self):
        model = LinearPE()
        obs = np.array([[1., 0., 7.5], [1., 0., -7.5]])
        u = np.array([0.5, -0.5])
        raw = predictions(model, obs, u)
        expected = obs[:, 2, None] + u[:, None] * GRID
        np.testing.assert_allclose(raw, expected[..., None] + np.arange(-2, 3), atol=1e-6)
        # h=1 时 [6,7,8,9,10] 逐成员限幅后均值 7.4，先平均再限幅会误选 0.5。
        monitor = Monitor(model, 'A', 0.)
        for _ in range(10):
            monitor.observe(obs[0], u[0], obs[0], np.clip(raw[0, 0], -8, 8))
        d = monitor.decision()
        self.assertTrue(d['estimated'])
        self.assertFalse(d['corrected'])
        self.assertEqual(d['estimate'], 1.)

    def test_privileged_fields_and_future_do_not_change_actions(self):
        c = settings()
        c.update(steps=20, threshold_R=0.01, render_seed=None)
        c['planner'].update(horizon=3, population=24, elites=4, iterations=2)
        manifest = dict(config=c, seeds=seed_map(c), device='cpu', completed_episodes=0)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'eval').mkdir()
            for method in ('A', 'R'):
                with patch('experiment.gym.make', side_effect=[Replay(2.), Replay(-2.)]):
                    a, b = [episode(root, manifest, LinearPE(), 'eval', 1101, method, 2000, gain=g)
                            for g in (1., 0.8)]
                for key in ('gain', 'applied', 'reward_env', 'next_obs'):
                    self.assertFalse(np.array_equal(a[key][:11], b[key][:11]))
                for key in ('obs', 'estimate', 'model_gain', 'u'):
                    np.testing.assert_array_equal(a[key][:11], b[key][:11])
                np.testing.assert_array_equal(a['model_gain'][:10], np.ones(10))
                self.assertAlmostEqual(a['model_gain'][10], 0.5)

    def test_expected_mpc_propagates_one_mean_without_noise(self):
        planner = ExpectedMPC(LinearPE(), Config(horizon=3), 'cpu', (1, 2, 3))
        actions = torch.tensor([[1., -1., 0.], [2., 1., 1.]])
        # 先平均增量再限幅，两条候选的动作前速度依次为 [7,8,7]、[7,8,8]。
        for _ in range(2):
            score = planner.score(torch.tensor([0., 7.]), actions)
            torch.testing.assert_close(score, torch.tensor([-16.202, -17.706]))
