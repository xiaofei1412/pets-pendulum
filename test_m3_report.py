"""合成记录验证报表口径，不启动环境或模型。"""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from m3_report import read_model, report
from report import write_table


def fixture(folder, train):
    folder.mkdir()
    c = dict(steps=200, train_seed=train, early_seeds=[71], eval_seeds=[71, 72],
             calibration_seeds=[73], checkpoints=[200, 400], gains=[1., .8, .6])
    meta = dict(config=c, seeds=dict(train=[74, 75]), status='completed')
    (folder / 'manifest.json').write_text(json.dumps(meta), encoding='utf8')
    tasks = [('train', 0, 74, 'U', 1.), ('train', 200, 75, 'B', 1.),
             ('early', 200, 71, 'B', 1.), ('calibration', 400, 73, 'B', 1.)]
    for reset in c['eval_seeds']:
        tasks.append(('eval', 0, reset, 'U', 1.))
        tasks.extend(('eval', 400, reset, 'B', gain) for gain in c['gains'])
    rows = []
    for i, (phase, step, reset, method, gain) in enumerate(tasks):
        # 第二个评估初态永不达标，必须进入全样本均值且不能改变学习曲线末点。
        ok = reset != 72
        obs = np.tile([1. if ok else -1., 0., 0.], (200, 1))
        u = np.full(200, 2. if method == 'U' else (1. if phase == 'early' else train-11))
        applied = u.astype('f') * gain
        cmd = -(0. if ok else np.pi**2) - .001*u**2
        env = -(0. if ok else np.pi**2) - .001*applied.astype(float)**2
        path = f'{i}.npz'
        np.savez(folder / path, obs=obs, next_obs=obs, u=u, applied=applied, gain=np.full(200, gain),
                 reward_cmd=cmd, reward_env=env, model_gain=np.ones(200), latency_ms=np.ones(200),
                 terminated=np.zeros(200, bool), truncated=np.arange(200) == 199,
                 train_seed=np.full(200, train), planner_seed=np.full(200, train))
        rows.append(dict(phase=phase, train_seed=train, planner_seed=train, checkpoint_step=step,
                         method=method, reset_seed=reset, gain=gain, trajectory=path, status='completed',
                         return_cmd=cmd.sum(), return_env=env.sum(), stable_fraction=int(ok),
                         time_to_stable=20 if ok else ''))
    write_table(folder / 'episodes.csv', rows)


class TestM3Report(unittest.TestCase):
    def test_curve_pairing_and_failures(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folders = [root / 'a', root / 'b']
            for folder, train in zip(folders, (11, 12)):
                fixture(folder, train)
            report(root, folders)

            def rows(name):
                with (root / (name+'.csv')).open(encoding='utf8') as f:
                    return list(csv.DictReader(f))

            curve = [float(r['return_cmd']) for r in rows('learning') if r['train_seed'] == 'all']
            np.testing.assert_allclose(curve, [-.2, -.1])
            gap = [float(r['mean']) for r in rows('pooled') if r['contrast'] == 'B(1)-U(1)']
            np.testing.assert_allclose(gap, [.7, .035, .14, .525])
            full, = [r for r in rows('groups') if r['train_seed'] == 'all' and r['period'] == 'all'
                     and r['phase'] == 'eval' and r['method'] == 'B' and float(r['gain']) == 1.]
            self.assertEqual(int(full['failures']), 2)
            self.assertAlmostEqual(float(full['return_cmd']), -100*np.pi**2 - .1)
            self.assertTrue((root / 'learning.png').stat().st_size)
            table = folders[0] / 'episodes.csv'
            original = table.read_text(encoding='utf8').splitlines()
            for lines in (original[:-1], original + [original[-1]]):
                table.write_text('\n'.join(lines), encoding='utf8')
                with self.assertRaises(AssertionError):
                    read_model(folders[0], {})
