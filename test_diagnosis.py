"""合成回放核验预警、分层和校准隔离，不运行环境。"""

import csv
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from diagnosis import formal_diagnose, warning_metrics
from model import Ensemble
from report import write_table


class TestDiagnosis(unittest.TestCase):
    def test_precision_recall_and_degenerate_cases(self):
        y = np.array([True, False, True, False])
        score = np.array([2., 2., 1., 0.])
        m = warning_metrics(y, score, score > 1.)
        self.assertEqual([m[k] for k in ('tp', 'fp', 'fn', 'tn')], [1, 1, 1, 1])
        # 两个同分的最高分样本同时纳入，前两档精确率为 1/2 和 2/3。
        self.assertAlmostEqual(m['average_precision'], 7 / 12)
        self.assertAlmostEqual(m['pr_auc'], 2 / 3)
        self.assertAlmostEqual(m['ap_minus_prevalence'], 1 / 12)
        for threshold in (-1., 2.):
            m = warning_metrics(y, score, score > threshold)
            self.assertTrue(m['constant_alarm'])
            self.assertEqual(m['recall_minus_fpr'], 0.)
        for label in (True, False):
            m = warning_metrics(np.full(4, label), score, score > 1.)
            self.assertFalse(m['has_both_classes'])
            self.assertIsNone(m['recall_minus_fpr'])
            self.assertIsNone(m['fpr' if label else 'average_precision'])

    def test_synthetic_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'synthetic'
            (src / 'checkpoints').mkdir(parents=True)
            model = Ensemble()
            for p in model.parameters():
                p.detach().zero_()
            checkpoint = src / 'checkpoints' / '2000.pt'
            torch.save(model.state_dict(), checkpoint)
            c = dict(train_seed=11, calibration_seeds=[1200], eval_seeds=[1104],
                     steps=200, gains=[1., .8, .6])
            meta = dict(config=c, status='completed', protocol='v1.0',
                        model_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            (src / 'manifest.json').write_text(json.dumps(meta), encoding='utf8')
            rows = []
            for phase, reset, gain in [('calibration', 1200, 1.), *[('eval', 1104, g) for g in c['gains']]]:
                # 零增量模型。校准没有误差，测试时先越过稳定边界再回到稳定范围。
                obs = np.tile([1., 0., 0.], (201, 1))
                if phase == 'eval':
                    obs[50:100, 2] = 2.
                path = f'{phase}_{gain}.npz'
                np.savez(src / path, obs=obs[:-1], next_obs=obs[1:], u=np.full(200, .25),
                         delta_mean=np.zeros((200, 5, 2)), gain=np.full(200, gain),
                         terminated=np.zeros(200, bool), truncated=np.arange(200) == 199,
                         reward_cmd=np.zeros(200))
                rows.append(dict(phase=phase, method='B', train_seed=11, reset_seed=reset,
                                 checkpoint_step=2000, status='completed', gain=gain, trajectory=path))
            rows.append(dict(rows[-1], phase='early', checkpoint_step=200, trajectory='unused'))
            write_table(src / 'episodes.csv', rows)
            formal_diagnose(root, [src])

            def summary(name):
                with (root / name).open(encoding='utf8') as f:
                    return [r for r in csv.DictReader(f) if r['bounded'] == 'True'
                            and r['period'] == 'all' and r['reset_seed'] == 'all']

            events = summary('events.csv')
            self.assertEqual([float(r['gain']) for r in events], c['gains'])
            for r in events:
                self.assertEqual((r['eligible'], r['low_large'], r['stable_given_low_large']),
                                 ('190', '2', '0.5'))
            for r in summary('posture.csv'):
                self.assertEqual(r['steps'], '150' if r['stable_next'] == 'True' else '50')
                self.assertEqual(r['low_large'], '1')
            for r in summary('warnings.csv'):
                if r['subset'] == 'eligible' and r['signal'] == 'R':
                    self.assertEqual((r['tp'], r['fp'], r['fn'], r['tn']), ('0', '20', '2', '168'))
