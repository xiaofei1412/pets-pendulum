"""监测器与正式入口自检。除力矩核验外均用合成观测。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch

from adapt import GRID, Monitor, fit, predictions, signals
from experiment import Actuator, episode, seed_map, settings
from planner import Config, ExpectedMPC, reward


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
        return np.array([1., 0., self.omega]), raw, False, self.t == 20, {'future': self.future}


def replay(root, method, gain, future):
    c = settings(11)
    # 未选中信号的阈值故意高于合成数据，接反时首窗就会漏报。
    c.update(steps=20, threshold_R=0.01 if method == 'R' else 7.,
             threshold_D=1. if method == 'D' else 7., render_seed=None)
    c['planner'].update(horizon=3, population=24, elites=4, iterations=2)
    manifest = dict(config=c, seeds=seed_map(c), device='cpu', completed_episodes=0)
    with patch('experiment.gym.make', return_value=Replay(future)):
        return episode(root, manifest, LinearPE(), 'eval', 1101, method, 2000, gain=gain)


class TestAdapt(unittest.TestCase):
    def test_strong_attenuation(self):
        wrapped = Actuator(gym.make('Pendulum-v1'), gain=0.6)
        raw = gym.make('Pendulum-v1')
        self.addCleanup(wrapped.close)
        self.addCleanup(raw.close)
        obs, _ = wrapped.reset(seed=1100)
        np.testing.assert_array_equal(obs, raw.reset(seed=1100)[0])
        u = np.array([2.], dtype=np.float32)
        applied = np.array([1.2], dtype=np.float32)
        np.testing.assert_array_equal(wrapped.action(u), applied)
        nxt, r_env, *_ = wrapped.step(u)
        reference, r_raw, *_ = raw.step(applied)
        np.testing.assert_array_equal(nxt, reference)
        self.assertEqual(r_env, r_raw)
        c, s, omega = obs.astype(float)
        r_cmd = reward(np.arctan2(s, c), omega, 2.)
        self.assertAlmostEqual(r_env - r_cmd, 0.00256, delta=2e-7)
        print(f'g=0.6, u=2, applied=1.2, r_env-r_cmd={r_env-r_cmd:.8f}')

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
                ('R', 0.125, 0.1, True, False), ('D', 0.125, 0.1, True, False),
                ('A', 0.25, 1., True, True)]:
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

    def test_disagreement_and_residual_use_separate_histories(self):
        obs = np.array([1., 0., 0.])
        # 第一个窗口 D=2、R=1，第二个 D=0、R=3。信号恰等于阈值时不报警。
        for method, threshold, expected in [('D', 1., (True, False)), ('D', 2., (False, False)),
                                            ('R', 1., (False, True)), ('R', 3., (False, False))]:
            monitor = Monitor(LinearPE(), method, threshold)
            for points, alarm in zip((np.array([-2., 0., 1., 2., 4.]), np.full(5, 3.)), expected):
                for _ in range(10):
                    monitor.observe(obs, 1., obs, points)
                choice = monitor.decision()
                self.assertEqual(choice['triggered'], alarm)
                self.assertEqual(choice['estimated'], alarm)
                self.assertEqual(choice['model_gain'], 0.5 if alarm else 1.)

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
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'eval').mkdir()
            for method in ('A', 'R', 'D'):
                a, b = replay(root, method, 1., 2.), replay(root, method, .8, -2.)
                for key in ('gain', 'applied', 'reward_env', 'next_obs'):
                    self.assertFalse(np.array_equal(a[key][:11], b[key][:11]))
                for key in ('obs', 'D', 'R', 'eligible', 'triggered', 'estimate', 'model_gain', 'u'):
                    np.testing.assert_array_equal(a[key][:11], b[key][:11])
                np.testing.assert_array_equal(a['model_gain'][:10], np.ones(10))
                self.assertAlmostEqual(a['model_gain'][10], 0.5)

    def test_reused_controls(self):
        from formal import equivalent

        self.assertEqual(equivalent('K', 1.), 'B')
        self.assertEqual(equivalent('K', .8), 'K')
        self.assertEqual(equivalent('F', .8), 'A')
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'eval').mkdir()
            b, k = replay(root, 'B', 1., 2.), replay(root, 'K', 1., 2.)
            for key in ('model_gain', 'u', 'next_obs', 'reward_cmd'):
                np.testing.assert_array_equal(k[key], b[key])
            # p=1 时 F 的选择序列等于合格掩码，直接复用 A，无需生成另一条 F 轨迹。
            a = replay(root, 'A', .8, 2.)
            np.testing.assert_array_equal(a['estimated'], a['eligible'])
            self.assertTrue(a['corrected'].any())

    def test_expected_mpc_propagates_one_mean_without_noise(self):
        planner = ExpectedMPC(LinearPE(), Config(horizon=3), 'cpu', (1, 2, 3))
        actions = torch.tensor([[1., -1., 0.], [2., 1., 1.]])
        # 先平均增量再限幅，两条候选的动作前速度依次为 [7,8,7]、[7,8,8]。
        for _ in range(2):
            score = planner.score(torch.tensor([0., 7.]), actions)
            torch.testing.assert_close(score, torch.tensor([-16.202, -17.706]))
