"""M5-E1 切换诊断。b_ 字段始终在 B 的同一批状态与命令上回放。"""

import csv
from collections import defaultdict

import numpy as np

from adapt import GRID, WINDOW, fit, predictions, signals
from report import write_table


def replay_b(model, z, threshold):
    """每回合单独拟合。只用原始 h=1 日志做监测，评分重算全部候选。"""
    omega = z['next_obs'][:, 2].astype(float)
    t = np.arange(len(omega))
    sig = signals(omega, z['omega_bounded'], z['u'])
    eligible = sig['eligible']
    means = predictions(model, z['obs'], z['u']).clip(-8, 8).mean(-1)
    # fit 的第一个选择对应 t=10，仅使用 t=0..9，末条误差只参与评分。
    fitted = np.r_[np.ones(WINDOW), fit(omega[:, None] - means)]
    off = np.zeros(len(t), bool)
    for method, trigger in [('B', off), ('M', off), ('A', t >= WINDOW), ('R', sig['R'] > threshold)]:
        estimated = eligible & trigger
        h = np.where(eligible, .8, 1.) if method == 'M' else np.where(estimated, fitted, 1.)
        index = (GRID == h[:, None]).argmax(1)
        assert np.array_equal(GRID[index], h)
        pred = means[t, index]
        yield method, dict(b_eligible=eligible, b_triggered=trigger, b_estimated=estimated,
                           b_corrected=h != 1., b_h=h, b_pred=pred, b_error=abs(pred - omega))


def segments(gain, order):
    """age 从切换当步的 0 开始。初段没有切换，单独标 pre。"""
    changes = np.flatnonzero(np.diff(gain)) + 1
    direction = np.full(len(gain), 'pre' if order == 'block' else 'all', dtype='U14')
    age = np.full(len(gain), -1)
    for s, stop in zip(changes, [*changes[1:], len(gain)]):
        age[s:stop] = np.arange(stop-s)
        if order == 'block':
            direction[s:stop] = 'weak_to_normal' if gain[s] == 1 else 'normal_to_weak'
    bucket = np.select([age < 0, age == 0, age < 10], ['pre', '0', '1-9'],
                       default='10-49' if order == 'block' else '10+')
    return changes, dict(direction=direction, age=np.where(age < 0, '', age.astype(str)), bucket=bucket)


def first_three(error):
    """返回本段首次连续三步达标的起点，未达到留空。"""
    ok = error <= .05 + 1e-12
    starts = np.flatnonzero(ok[:-2] & ok[1:-1] & ok[2:])
    return int(starts[0]) if starts.size else None


def summarize(order, method, episodes):
    data = {k: np.concatenate([e[k] for e in episodes]) for k in episodes[0]}
    if order == 'block':
        bins = [(d, b) for d in ('normal_to_weak', 'weak_to_normal') for b in ('0', '1-9', '10-49')]
    else:
        bins = [('all', b) for b in ('pre', '0', '1-9', '10+')]
    for direction, bucket in [('all', 'all'), *bins]:
        mask = np.ones(len(data['t']), bool)
        if bucket != 'all':
            mask = (data['direction'] == direction) & (data['bucket'] == bucket)
        # 闭环覆盖所有步。B 上的预测比较排除冷启动，保留低激励回退。
        history = mask & (data['t'] >= WINDOW)
        n, nh = mask.sum(), history.sum()
        counts = {k: data[k][mask].sum() for k in ('eligible', 'triggered', 'estimated', 'corrected')}
        yield dict(order=order, method=method, direction=direction, bucket=bucket, steps=n,
                   gain_mae=data['gain_error'][mask].mean() if n else None, **counts,
                   correction_rate=counts['corrected']/n if n else None,
                   stable_rate=data['stable_next'][mask].mean() if n else None,
                   b_steps=nh, b_mae=data['b_error'][history].mean() if nh else None)


def diagnose(root, traces, models, thresholds):
    groups, delays = defaultdict(list), []
    with (root/'mechanism_steps.csv').open('x', encoding='utf8', newline='') as f:
        writer = csv.writer(f)
        for (train, reset, order, start, m), b in traces.items():
            if m != 'B':
                continue
            changes, labels = segments(b['gain'], order)
            for method, replay in replay_b(models[train], b, thresholds[str(train)]['R']):
                key = dict(train_seed=train, reset_seed=reset, order=order, start=start, method=method)
                z = traces[train, reset, order, start, method]
                np.testing.assert_array_equal(z['gain'], b['gain'])
                error = abs(z['model_gain'] - z['gain'])
                cos, sin, omega = z['next_obs'].astype(float).T
                stable = (abs(np.arctan2(sin, cos)) <= np.pi/12) & (abs(omega) <= 1)
                closed = {k: z[k] for k in ('eligible', 'triggered', 'estimated', 'corrected')}
                data = dict(t=np.arange(len(error)), gain=z['gain'], model_gain=z['model_gain'],
                            gain_error=error, **closed, stable_next=stable, **labels, **replay)
                if not groups:
                    writer.writerow([*key, *data])
                groups[order, method].append(data)
                cols = [v.astype(int) if v.dtype == bool else v for v in data.values()]
                writer.writerows([*key.values(), *row] for row in zip(*cols, strict=True))
                if order == 'block':
                    for s, stop in zip(changes, [*changes[1:], len(error)]):
                        delay = first_three(error[s:stop])
                        delays.append(dict(**key, s=s, direction=labels['direction'][s],
                                           reached=int(delay is not None), delay=delay))
    write_table(root/'mechanism.csv', [r for k, v in groups.items() for r in summarize(*k, v)])
    write_table(root/'delays.csv', delays)
    summary = []
    for method in 'BMAR':
        for direction in ('normal_to_weak', 'weak_to_normal'):
            rows = [r for r in delays if r['method'] == method and r['direction'] == direction]
            hits = [r['delay'] for r in rows if r['reached']]
            summary.append(dict(method=method, direction=direction, switches=len(rows), reached=len(hits),
                                missed=len(rows)-len(hits), median_delay=np.median(hits) if hits else None))
    write_table(root/'delay_summary.csv', summary)
