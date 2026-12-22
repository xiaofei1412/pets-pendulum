"""Offline M2a tables from frozen normal and attenuated runs."""

import csv
import hashlib
import json

import numpy as np

from plots import plot_intervention


PERIODS = {'all': (0, 200), '0-9': (0, 10), '10-49': (10, 50), '50-199': (50, 200)}
DIFFS = ('b_shift', 'k_b', 'k10_b', 'k_k10', 'b_u')


def write_table(path, rows):
    with path.open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_run(folder):
    m = json.loads((folder / 'manifest.json').read_text(encoding='utf8'))
    assert m['status'] == 'completed'
    with (folder / 'episodes.csv').open(encoding='utf8') as f:
        rows = [r for r in csv.DictReader(f) if r['phase'] == 'eval']
    records = {}
    for row in rows:
        method, seed = row['method'], int(row['reset_seed'])
        key = (method, seed)
        assert key not in records and row['status'] == 'completed'
        assert int(row['train_seed']) == m['config']['train_seed']
        assert int(row['checkpoint_step']) == (0 if method == 'U' else 2000)
        # v0.1 的轨迹路径只有方法及初态，原文件保持只读。
        path = row.get('trajectory', f'eval/{method}_{seed}.npz')
        with np.load(folder / path) as data:
            z = dict(data)
        assert np.max(np.abs(z['u'])) <= 2 and np.isfinite(z['latency_ms']).all()
        assert len(z['u']) == 200 and z['gain'].min() == z['gain'].max() == m['config']['gain']
        assert not z['terminated'].any() and np.flatnonzero(z['truncated']).tolist() == [199]
        np.testing.assert_array_equal(z['obs'][1:], z['next_obs'][:-1])
        np.testing.assert_array_equal(z['applied'], z['u'].astype('f') * m['config']['gain'])
        obs = z['obs'].astype(float)
        cost = np.arctan2(obs[:, 1], obs[:, 0])**2 + 0.1 * obs[:, 2]**2
        np.testing.assert_allclose(z['reward_cmd'], -cost - 0.001 * z['u'].astype(float)**2, atol=1e-10, rtol=0)
        np.testing.assert_allclose(z['reward_env'], -cost - 0.001 * z['applied']**2, atol=4e-6, rtol=0)
        for label in ('cmd', 'env'):
            assert abs(z['reward_'+label].sum() - float(row['return_'+label])) < 1e-8
        total = metrics(z, 0, 200)
        assert total['stable_last50'] == float(row['stable_fraction'])
        assert str(total['hold_step'] or '') == row['time_to_stable']
        if 'model_gain' in z:
            h = np.ones(200)
            if method in ('K', 'K10'):
                h[0 if method == 'K' else 10:] = 0.8
            np.testing.assert_array_equal(z['model_gain'], h)
        z['path'] = f'{folder.name}/{path}'
        records[key] = z
    return m, records


def metrics(z, lo, hi):
    u = z['u'].astype(float)
    # 将 |u_t-u_{t-1}| 归入时刻 t 所属时段，仅 t=0 无前项。
    du = np.diff(u)[max(0, lo - 1):hi - 1]
    s = slice(lo, hi)
    after = z['next_obs'].astype(float)
    ok = (abs(np.arctan2(after[:, 1], after[:, 0])) <= np.pi / 12) & (abs(after[:, 2]) <= 1)
    hold = np.flatnonzero(np.convolve(ok, np.ones(20), 'valid') == 20) + 20
    ms = z['latency_ms'][s]
    result = dict(steps=hi-lo, return_cmd=z['reward_cmd'][s].sum(), return_env=z['reward_env'][s].sum(),
                  stable_rate=ok[s].mean(), stable_last50=ok[-50:].mean(),
                  hold_step=int(hold[0]) if hold.size else None,
                  first_hold_in_period=int(bool(hold.size and lo < hold[0] <= hi)),
                  saturation=(abs(u[s]) >= 1.99).mean(), rms_u=np.sqrt(np.mean(u[s]**2)),
                  mean_abs_du=abs(du).mean(), speed_boundary=(abs(after[s, 2]) == 8).mean(),
                  mean_ms=ms.mean(), p50_ms=np.median(ms), p95_ms=np.percentile(ms, 95),
                  mae_raw=None, mae_bounded=None)
    if 'delta_mean' in z:
        # 只报告未作增益调整的预测。限幅必须先于成员聚合。
        raw = z['obs'][s, 2:3].astype(float) + z['delta_mean'][s, :, 1]
        bounded = raw.clip(-8, 8)
        if 'omega_bounded' in z:
            np.testing.assert_array_equal(z['omega_raw'][s], raw)
            np.testing.assert_array_equal(z['omega_bounded'][s], bounded)
        result['mae_raw'] = abs(raw.mean(1) - after[s, 2]).mean()
        result['mae_bounded'] = abs(bounded.mean(1) - after[s, 2]).mean()
    return result


def report(root, inputs):
    details, pairs, summary, groups = [], [], [], []
    for train, normal, shift in zip((11, 12), inputs[:2], inputs[2:]):
        base, full = read_run(normal)
        weak, low = read_run(shift)
        assert len(full) == 16 and len(low) == 24
        assert base['config']['gain'] == 1 and weak['config']['gain'] == 0.8
        assert weak['parent'] == normal.name and weak['seeds'] == base['seeds']
        assert base['config']['train_seed'] == weak['config']['train_seed'] == train
        assert weak['model_sha256'] == hashlib.sha256((normal/'checkpoints/2000.pt').read_bytes()).hexdigest()
        for period, (lo, hi) in PERIODS.items():
            batch, times = [], {}
            for reset in range(1100, 1108):
                traces = dict(u_1=full['U', reset], b_1=full['B', reset], b_08=low['B', reset],
                              k=low['K', reset], k10=low['K10', reset])
                if period == 'all':
                    for field in ('obs', 'u', 'next_obs', 'reward_cmd', 'reward_env', 'applied'):
                        np.testing.assert_array_equal(traces['b_08'][field][:10], traces['k10'][field][:10])
                key = dict(train_seed=train, reset_seed=reset, period=period)
                j = {}
                for name, z in traces.items():
                    np.testing.assert_array_equal(z['obs'][0], traces['b_1']['obs'][0])
                    values = metrics(z, lo, hi)
                    details.append(dict(**key, group=name, trajectory=z['path'], **values))
                    times.setdefault(name, []).append(z['latency_ms'][lo:hi])
                    j[name] = values['return_cmd']
                batch.append(dict(**key, **j, b_shift=j['b_08']-j['b_1'], k_b=j['k']-j['b_08'],
                                  k10_b=j['k10']-j['b_08'], k_k10=j['k']-j['k10'], b_u=j['b_1']-j['u_1']))
            pairs.extend(batch)
            for diff in DIFFS:
                values = np.array([r[diff] for r in batch])
                # 逐个去掉一个初态看均值方向的敏感性，全样本仍是主结果。
                loo = (values.sum() - values) / 7
                summary.append(dict(train_seed=train, period=period, contrast=diff, n=8,
                                    mean=values.mean(), median=np.median(values), positive=(values > 0).sum(),
                                    zero=(values == 0).sum(), negative=(values < 0).sum(),
                                    leave_one_out_min=loo.min(), leave_one_out_max=loo.max()))
            for group, time in times.items():
                rows = [r for r in details if r['train_seed'] == train and r['period'] == period and r['group'] == group]
                holds = [r['hold_step'] for r in rows if r['hold_step'] is not None]
                ms = np.array(time)
                fields = ('return_cmd', 'return_env', 'stable_rate', 'stable_last50', 'saturation',
                          'rms_u', 'mean_abs_du', 'speed_boundary', 'mae_raw', 'mae_bounded')
                avg = {k: np.mean([r[k] for r in rows]) if rows[0][k] is not None else None for k in fields}
                groups.append(dict(train_seed=train, period=period, group=group, n=8, **avg,
                                   successes=len(holds), hold_median=np.median(holds) if holds else None,
                                   first_holds=sum(r['first_hold_in_period'] for r in rows),
                                   mean_ms=ms.mean(), p50_ms=np.median(ms), p95_ms=np.percentile(ms, 95),
                                   mean_without_t0_ms=ms[:, int(lo == 0):].mean()))
    write_table(root / 'metrics.csv', details)
    write_table(root / 'paired.csv', pairs)
    write_table(root / 'by_seed.csv', summary)
    write_table(root / 'groups.csv', groups)
    plot_intervention(root)
