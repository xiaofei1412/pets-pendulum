"""M4 合成回归。只调用小型伪模型与回放环境。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from m4 import compare_prefix
from planner import Config, MPC
from test_adapt import LinearPE, replay


class TestM4(unittest.TestCase):
    def test_known_from_first_command(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'eval').mkdir()
            z = replay(root, 'K', .6, 2.)
        np.testing.assert_array_equal(z['model_gain'], .6)
        np.testing.assert_array_equal(z['applied'], .6*z['u'].astype('f'))
        np.testing.assert_allclose(z['reward_cmd'], -.1*z['obs'][:, 2]**2-.001*z['u']**2)
        # 原始成员预测必须以未缩放命令记录，避免知情信息进入监测。
        np.testing.assert_allclose(z['delta_mean'][:, 2, 1], z['u'], atol=1e-7)

    def test_known_rollout(self):
        model = LinearPE()
        mpc = MPC(model, Config(horizon=2), 'cpu', (1, 2, 3))
        mpc.model_gain = .6
        with patch.object(model, 'predict', wraps=model.predict) as predict:
            mpc.score(torch.zeros(2), torch.tensor([[2., -1.]]))
        self.assertEqual(predict.call_count, 2)
        for call, applied in zip(predict.call_args_list, (1.2, -.6)):
            actual = call.args[0][..., 3]
            torch.testing.assert_close(actual, torch.full_like(actual, applied))

    def test_causal_prefix(self):
        base = {k:np.zeros(200) for k in ('obs','u','next_obs','reward_cmd','delta_mean','delta_var')}
        z = dict(base, u=np.zeros(200), model_gain=np.ones(200))
        self.assertEqual(compare_prefix(base, z), 200)
        z['model_gain'][11] = .8
        z['u'][11] = .1
        self.assertEqual(compare_prefix(base, z), 11)
        z['u'][10] = .1
        with self.assertRaises(AssertionError):
            compare_prefix(base, z)
        z['model_gain'][9] = .8
        with self.assertRaises(AssertionError):
            compare_prefix(base, z)
