"""真实环境只用于核对接口，规划器测试使用已知分布的假模型。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import torch

from experiment import Actuator, planning_gain, save_npz, trajectory_name
from model import Ensemble, targets, wrap
from planner import Config, MPC, reward


class TaggedModel:
    """成员 k 令下一角速度均值为 k，以便从下一步输入追踪粒子。"""

    def __init__(self, variance=0.0):
        self.variance = variance
        self.inputs = []

    def predict(self, x):
        self.inputs.append(x.clone())
        delta = torch.zeros_like(x[..., :2])
        delta[..., 0] = 0.5 * x[..., 3]  # 不同候选产生不同角度，混组会改变得分。
        delta[..., 1] = torch.arange(x.size(0))[:, None] - x[..., 2]
        return delta, torch.full_like(delta, self.variance)


class TestPETS(unittest.TestCase):
    def test_environment(self):
        raw = gym.make("Pendulum-v1", render_mode="rgb_array")
        wrapped = Actuator(gym.make("Pendulum-v1"), gain=1.0)
        self.addCleanup(raw.close)
        self.addCleanup(wrapped.close)
        np.testing.assert_array_equal(raw.action_space.low, [-2])
        np.testing.assert_array_equal(raw.action_space.high, [2])
        raw.reset(seed=42)
        r_zero = raw.step(np.array([0], dtype=np.float32))[1]
        obs, _ = raw.reset(seed=42)
        np.testing.assert_array_equal(obs, wrapped.reset(seed=42)[0])
        frame = raw.render()
        self.assertEqual(frame.shape, (500, 500, 3))
        max_error = 0
        for t, u in enumerate(np.linspace(2, -2, 200, dtype=np.float32)):
            action = np.array([u])
            nxt, r, done, timeout, _ = raw.step(action)
            other, rw, dw, tw, _ = wrapped.step(action)
            np.testing.assert_array_equal(other, nxt)
            self.assertEqual((dw, tw), (done, timeout))
            self.assertEqual((done, timeout), (False, t == 199))
            self.assertAlmostEqual(r, rw)
            before = reward(np.arctan2(obs[1], obs[0]), obs[2], u)
            max_error = max(max_error, abs(float(before) - r))
            if t == 0:
                self.assertAlmostEqual(r - r_zero, -0.004, places=7)
                self.assertFalse(np.array_equal(frame, raw.render()))
                print(f"reset(42)={obs}, u={u}, next={nxt}, r={r:.8f}, Δr={r-r_zero:.8f}")
            obs = nxt
        print(f"identity: 200 steps, max |r_before-r_env|={max_error:.3g}, RGB={frame.shape}")
        self.assertLess(max_error, 4e-6)

    def test_short_arc(self):
        angle = torch.deg2rad(torch.tensor([179., -179.]))
        obs = torch.stack([angle.cos(), angle.sin(), torch.tensor([-1., 2.])], dim=1)
        delta = targets(obs[:1], obs[1:])[0]
        self.assertAlmostEqual(delta[0].rad2deg().item(), 2., places=4)
        self.assertEqual(delta[1].item(), 3.)
        torch.testing.assert_close(wrap(angle[0] + delta[0]), angle[1])

    def test_variance_units(self):
        pe = Ensemble(members=2, width=8)
        pe.y_mean.copy_(torch.tensor([0.01, 1.]))
        pe.y_std.copy_(torch.tensor([0.1, 0.5]))
        mu = torch.tensor([1., 2.]).expand(2, 3, 2)
        logvar = torch.tensor([4., 0.25]).log().expand_as(mu)
        pe.forward = Mock(return_value=(mu, logvar))
        mean, variance = pe.predict(torch.zeros(2, 3, 4))
        torch.testing.assert_close(mean, torch.tensor([0.11, 2.]).expand_as(mu))
        torch.testing.assert_close(variance, torch.tensor([0.04, 0.0625]).expand_as(mu))

    def test_ts1(self):
        cfg = Config(members=2, particles=20, horizon=3, population=2, elites=1)
        state = torch.tensor([2.4, 0.])
        actions = torch.tensor([[1., 0.25, -1.], [2., -0.75, 0.]])
        model = TaggedModel()
        scores = MPC(model, cfg, "cpu", (1, 2, 3)).score(state, actions)
        # 初始 ω=0，之后每步一半粒子 ω=1。三项奖励只含两项速度代价。
        angles = torch.tensor([[2.4, 2.9, 3.025], [2.4, 3.4 - 2 * torch.pi, 3.025]])
        expected = -(angles.square().sum(1) + 2 * 0.1 / 2 + 0.001 * actions.square().sum(1))
        torch.testing.assert_close(scores, expected)
        for t, x in enumerate(model.inputs[:2]):
            self.assertEqual(x.shape, (2, 20, 4))
            for u in actions[:, t]:
                mask = x[..., 3] == u
                self.assertEqual(mask.sum(1).tolist(), [10, 10])
                if t == 1:
                    omega = x[..., 2][mask].reshape(2, 10)
                    self.assertEqual(omega.sum().item(), 10.)
                    # 两个新分组都应包含来自上一步不同成员的粒子。
                    self.assertTrue((omega.std(dim=1) > 0).all())
        noisy = TaggedModel(0.25)
        MPC(noisy, cfg, "cpu", (1, 2, 3)).score(state, actions)
        self.assertGreater(noisy.inputs[1][..., 2].unique().numel(), 20)

    def test_cem_maximizes(self):
        mpc = MPC(TaggedModel(), Config(horizon=2), "cpu", (1, 2, 3))
        goal = torch.tensor([0.7, -0.7])
        mpc.score = lambda state, actions: -(actions - goal).square().sum(dim=1)
        torch.testing.assert_close(mpc.optimize(torch.zeros(2)), goal, rtol=0, atol=0.15)

    def test_mpc_replans(self):
        mpc = MPC(TaggedModel(), Config(horizon=3), "cpu", (1, 2, 3))
        mpc.optimize = Mock(side_effect=[torch.tensor([1., -2., 0.5]), torch.tensor([0., 1., 1.])])
        self.assertEqual(mpc.act(np.array([1., 0., 0.], dtype=np.float32)), 1.)
        torch.testing.assert_close(mpc.mean, torch.tensor([-2., 0.5, 0.]))
        self.assertEqual(mpc.act(np.array([0., 1., 2.], dtype=np.float32)), 0.)
        torch.testing.assert_close(mpc.optimize.call_args.args[0], torch.tensor([torch.pi / 2, 2.]))


class TestIntervention(unittest.TestCase):
    def test_weakened_actuator(self):
        raw = gym.make("Pendulum-v1")
        wrapped = Actuator(gym.make("Pendulum-v1"), gain=0.8)
        self.addCleanup(raw.close)
        self.addCleanup(wrapped.close)
        obs, _ = wrapped.reset(seed=1100)
        np.testing.assert_array_equal(obs, raw.reset(seed=1100)[0])
        command = np.array([2.], dtype=np.float32)
        applied = np.array([1.6], dtype=np.float32)
        np.testing.assert_array_equal(wrapped.action(command), applied)
        nxt, r_env, *_ = wrapped.step(command)
        reference, r_raw, *_ = raw.step(applied)
        np.testing.assert_array_equal(nxt, reference)
        self.assertEqual(r_env, r_raw)
        self.assertEqual(command[0], 2.)
        c, s, omega = obs.astype(float)
        r_cmd = reward(np.arctan2(s, c), omega, 2.)
        self.assertAlmostEqual(r_env - r_cmd, 0.00144, delta=2e-7)
        print(f"g=0.8, u=2, applied=1.6, r_env-r_cmd={r_env-r_cmd:.8f}")

    def test_model_gain_only_scales_dynamics(self):
        model = TaggedModel()
        cfg = Config(members=1, particles=1, horizon=3)
        mpc = MPC(model, cfg, "cpu", (1, 2, 3))
        self.assertEqual(mpc.model_gain, 1.)
        mpc.model_gain = 0.8
        score = mpc.score(torch.zeros(2), torch.tensor([[2., -1., 0.5]]))
        inputs = torch.stack([x[0, 0, 3] for x in model.inputs])
        torch.testing.assert_close(inputs, torch.tensor([1.6, -0.8, 0.4]))
        # 假模型每次转过输入的一半，奖励按原命令和动作前角度计算。
        expected = -(0.8**2 + 0.4**2 + 0.001 * (2**2 + 1 + 0.5**2))
        self.assertAlmostEqual(score.item(), expected, places=6)

    def test_gain_schedule(self):
        self.assertEqual(planning_gain("K", 0, 1.), 1.)
        for t in (0, 9, 10, 199):
            self.assertEqual(planning_gain("B", t, 0.8), 1.)
            self.assertEqual(planning_gain("K", t, 0.8), 0.8)
            self.assertEqual(planning_gain("K10", t, 0.8), 1. if t < 10 else 0.8)
        with self.assertRaises(ValueError):
            planning_gain("unknown", 0, 0.8)

    def test_trajectory_isolation(self):
        key = (11, 2000, 0.8, "B", 1100)
        name = trajectory_name(*key)
        names = {name}
        for i, value in enumerate((12, 1000, 1., "K", 1101)):
            names.add(trajectory_name(*key[:i], value, *key[i + 1:]))
        self.assertEqual(len(names), 6)
        with TemporaryDirectory() as folder:
            path = Path(folder) / name
            save_npz(path, u=[2.])
            with self.assertRaises(FileExistsError):
                save_npz(path, u=[1.])
            with np.load(path) as data:
                np.testing.assert_array_equal(data["u"], [2.])


if __name__ == "__main__":
    unittest.main()
