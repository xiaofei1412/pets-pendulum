"""合成完整小矩阵，核对分母、引用、配对与搜索流隔离。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from adapt import signals
from formal import matrix, rows
from m4_report import report, sensitivity
from report import write_table


def fixture(folder, c, jobs):
    folder.mkdir()
    config = dict(c, threshold_D=.5, threshold_R=.5)
    (folder/'manifest.json').write_text(json.dumps(dict(config=config)), encoding='utf8')
    records = []
    for i, r in enumerate(jobs):
        train, planner, g, method = (r[k] for k in ('train_seed', 'planner_seed', 'gain', 'method'))
        if train != c['train_seed'] or r['phase'] != 'eval':
            continue
        ok = r['reset_seed'] == 71
        obs = np.tile([1. if ok else -1., 0., 0.], (200, 1))
        t = np.arange(200)
        u = (t >= 10).astype(float) if ok else np.zeros(200)
        h, extra = np.ones(200), {}
        if method == 'K':
            h[:] = g
        if method in ('A', 'D', 'R'):
            # t=10 时 R 与 A 已触发，但首个合格窗口在 t=11；第二个初态始终低激励。
            if ok and method != 'D':
                h[11:] = g
                if g == .8:
                    u[12:] = (train-10)/2 if train == planner else 2.
                if g == .6 and method == 'R':
                    h[-1] = 1.
            bounded = np.ones((200, 5))
            extra = signals(obs[:, 2], bounded, u)
            triggered = (t >= 10) & (method != 'D')
            extra.update(omega_bounded=bounded, triggered=triggered, estimated=triggered & extra['eligible'],
                         corrected=h != 1, estimate=h, monitor_ms=np.full(200, .1))
        applied = u.astype('f')*g
        cmd = -(0. if ok else np.pi**2) - .001*u**2
        env = -(0. if ok else np.pi**2) - .001*applied.astype(float)**2
        path = f'{i}.npz'
        np.savez(folder/path, obs=obs, next_obs=obs, u=u, applied=applied, gain=np.full(200, g),
                 reward_cmd=cmd, reward_env=env, model_gain=h, latency_ms=np.ones(200),
                 terminated=np.zeros(200, bool), truncated=t == 199, train_seed=np.full(200, train),
                 planner_seed=np.full(200, planner), **extra)
        records.append(dict(r, trajectory=path, status='completed', return_cmd=cmd.sum(), return_env=env.sum(),
                            stable_fraction=int(ok), time_to_stable=20 if ok else ''))
    write_table(folder/'episodes.csv', records)


class TestM4Report(unittest.TestCase):
    def test_report(self):
        trains = (11, 12)
        plan, jobs, later, aliases = matrix(trains, [71, 72], [73], 'cpu')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old, new = ([root/f'{phase}_{s}' for s in trains] for phase in ('old', 'new'))
            for s, a, b in zip(trains, old, new):
                c = plan['configs'][str(s)]
                fixture(a, c, jobs)
                fixture(b, c, later)
            report(root, old, new, aliases)
            self.assertEqual(len(rows(root/'metrics.csv')), 64*4)
            self.assertEqual(len(rows(root/'failures.csv')), 32)
            self.assertEqual(len(rows(root/'reuse.csv')), 8)
            self.assertEqual(len(rows(root/'ra_steps.csv')), 12*200)
            diff = [r for r in rows(root/'ra_overlap.csv') if r['identical'] == '0']
            self.assertEqual([(r['first_h_diff_t'], r['same_steps']) for r in diff], [('199', '199')]*2)
            stats = {r['method']: r for r in rows(root/'groups.csv') if r['period'] == 'all'
                     and r['stream'] == 'main' and r['gain'] == '0.8' and r['train_seed'] == 'all'}
            self.assertEqual([int(stats['R'][k]) for k in ('triggered', 'eligible', 'estimated', 'corrected')],
                             [760, 378, 378, 378])
            self.assertEqual(stats['D']['estimated'], '0')
            self.assertEqual(stats['K']['corrected'], '800')
            self.assertEqual(stats['K']['estimated'], '')
            first = [r for r in rows(root/'metrics.csv') if r['period'] == 'all' and r['method'] == 'R'
                     and r['gain'] == '0.8' and r['reset_seed'] == '71'][0]
            self.assertEqual([first[f'first_{k}_t'] for k in ('trigger', 'eligible', 'estimate', 'correction')],
                             ['10', '11', '11', '11'])
            pairs = [r for r in rows(root/'pooled.csv') if r['period'] == 'all' and r['gain'] == '0.8'
                     and r['contrast'] == 'R-B']
            gap = .188*.75
            np.testing.assert_allclose([float(r['mean']) for r in pairs], [gap/4, -.188*3/2])
            self.assertAlmostEqual(float(pairs[0]['omit_reset_seed_max']), gap/2)
            self.assertEqual(sum(int(r['sign_reversed']) for r in rows(root/'streams.csv')), 1)
            with self.assertRaises(AssertionError):
                report(root, old, new, aliases[:-1])

    def test_concentration(self):
        omitted, bottoms = [], []
        x = np.array([[8., 1., -3.], [2., 0., 1.]])
        batch = [dict(delta=y, bottom_class='fewer' if y > 1 else 'same') for y in x.ravel()]
        sensitivity({}, batch, x, [11, 12], [71, 72, 73], omitted, bottoms)
        np.testing.assert_allclose([r['mean'] for r in omitted], [1, 2, -.25, 2, 2.75])
        self.assertEqual([r['delta_sum'] for r in bottoms], [10, -1, 0])
        self.assertEqual([r['abs_delta_sum'] for r in bottoms], [10, 5, 0])
