"""M5-E1 闭环统计。逐方向配对，先平均互补开局，再平均初态和模型。"""

import csv
from collections import defaultdict
from itertools import product

import numpy as np

from control_report import first, timing
from m3_report import group_stats, pair_stats
from m4_report import gate_stats, sensitivity
from report import PERIODS, metrics, write_table


ORDERS = ('block', 'mix')
STARTS = ('normal', 'weak')
CONTRASTS = ('A-M', 'M-B', 'A-B', 'R-B', 'R-A', 'R-M')
FLAGS = ('eligible', 'triggered', 'estimated', 'corrected')


def episode(z):
    # 每个过底记在对应后继状态，含末态。切换不重置连续稳定判据。
    states = np.vstack((z['obs'][0], z['next_obs'])).astype(float)
    theta = np.arctan2(states[:, 1], states[:, 0])
    assert abs(np.diff(np.unwrap(theta))).max() < .401
    bottom = abs(np.diff(theta)) > np.pi
    stable = (abs(theta[1:]) <= np.pi/12) & (abs(states[1:, 2]) <= 1)
    # 与 M4 一致，首次事件、达标、末段状态为整回合属性，回报、开销等按各时段计。
    events = {f'first_{event}_t': first(z[flag]) for flag, event in
              zip(FLAGS, ('eligible', 'trigger', 'estimate', 'correction'))}
    for period, (lo, hi) in PERIODS.items():
        d = metrics(z, lo, hi)
        hold = d['hold_step']
        d.update(timing(z['latency_ms'][None, lo:hi], lo))
        d.update(gate_stats(hi-lo, *(z[k][lo:hi].sum() for k in FLAGS)))
        fit = z['fit_ms'][lo:hi].sum()
        steps = np.flatnonzero(bottom[lo:hi]) + lo + 1
        yield dict(period=period, **d, **events, success=int(hold is not None),
                   last50_all=int(stable[-50:].all()), lost_after_hold=int(hold is not None and not stable[hold:].all()),
                   bottom_count=len(steps), bottom_steps=steps.tolist(),
                   low_excitation=(~z['eligible'][max(10, lo):hi]).sum(),
                   gain_mae=abs(z['model_gain'][lo:hi]-z['gain'][lo:hi]).mean(),
                   monitor_ms=z['monitor_ms'][lo:hi].mean(), prediction_ms=z['prediction_ms'][lo:hi].mean(),
                   fit_total_ms=fit, fit_mean_ms=fit/d['estimated'] if d['estimated'] else None)


def summarize(root, traces):
    details, buckets, groups = {}, defaultdict(list), []
    for key, z in traces.items():
        train, reset, order, start, method = key
        for d in episode(z):
            row = dict(train_seed=train, reset_seed=reset, order=order, start=start, method=method,
                       trajectory=z['trajectory'], **d)
            details[key, d['period']] = row
            for seed, direction in product((train, 'all'), (start, 'both')):
                buckets[seed, order, direction, method, d['period']].append((row, z))
    for (seed, order, start, method, period), runs in buckets.items():
        stats = group_stats(runs, *PERIODS[period])
        counts = [sum(r[k] for r, _ in runs) for k in FLAGS]
        stats.update(gate_stats(stats['steps'], *counts))
        for k in ('last50_all', 'lost_after_hold', 'low_excitation', 'fit_total_ms'):
            stats[k] = sum(r[k] for r, _ in runs)
        for k in ('monitor_ms', 'prediction_ms', 'gain_mae'):
            stats[k] = np.mean([r[k] for r, _ in runs])
        stats['fit_mean_ms'] = stats['fit_total_ms']/stats['estimated'] if stats['estimated'] else None
        groups.append(dict(train_seed=seed, order=order, start=start, method=method, period=period, **stats))
    rows = list(details.values())
    write_table(root/'metrics.csv', rows)
    write_table(root/'groups.csv', groups)
    with (root/'failures.csv').open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(r for r in rows if r['period'] == 'all' and not r['success'])
    return details


def paired_tables(root, details, trains, resets):
    pairs, components, by_seed, pooled, omitted, bottoms = [], [], [], [], [], []

    def summarize_gap(key, x, batch=()):
        for train, y in zip(trains, x):
            by_seed.append(dict(**key, train_seed=train, **pair_stats([y])))
        # 只有单一时序、单一开局的真实轨迹对才有过底分类。
        bounds = sensitivity(key, batch, x, trains, resets, omitted, bottoms if batch else [])
        means = x.mean(1)
        pooled.append(dict(**key, **pair_stats(x), seed_median=np.median(means),
                           seeds_positive=(means > 0).sum(), seeds_zero=(means == 0).sum(),
                           seeds_negative=(means < 0).sum(), **bounds))

    for period in PERIODS:
        gaps = {}
        for order, contrast in product(ORDERS, CONTRASTS):
            for start in STARTS:
                key = dict(order=order, start=start, contrast=contrast, period=period)
                batch = []
                for train, reset in product(trains, resets):
                    a, b = [(train, reset, order, start, m) for m in contrast.split('-')]
                    ja, jb = (details[k, period]['return_cmd'] for k in (a, b))
                    na, nb = (details[k, 'all']['bottom_count'] for k in (a, b))
                    batch.append(dict(**key, train_seed=train, reset_seed=reset,
                                      left_return=ja, right_return=jb, delta=ja-jb,
                                      left_bottoms_full=na, right_bottoms_full=nb,
                                      bottom_class='fewer' if na < nb else 'more' if na > nb else 'same'))
                pairs.extend(batch)
                x = np.array([r['delta'] for r in batch]).reshape(len(trains), len(resets))
                summarize_gap(key, x, batch)
                gaps[order, contrast, start] = x
            summarize_gap(dict(key, start='both'), np.mean([gaps[order, contrast, s] for s in STARTS], axis=0))

        # 每格保留两种时序、两个方向的 A−M，先对同方向作差。
        cols = {f'{o}_{s}': gaps[o, 'A-M', s] for o, s in product(ORDERS, STARTS)}
        for start in STARTS:
            cols[f'd_{start}'] = cols[f'block_{start}'] - cols[f'mix_{start}']
        cols['d'] = (cols['d_normal'] + cols['d_weak'])/2
        for start, field in [('normal', 'd_normal'), ('weak', 'd_weak'), ('both', 'd')]:
            summarize_gap(dict(order='block-mix', start=start, contrast='A-M', period=period), cols[field])
        for i, train in enumerate(trains):
            for j, reset in enumerate(resets):
                components.append(dict(train_seed=train, reset_seed=reset, period=period,
                                       **{k: v[i, j] for k, v in cols.items()}))
    for name, table in [('paired', pairs), ('t_components', components), ('by_seed', by_seed), ('pooled', pooled),
                        ('leave_one_out', omitted), ('bottoms', bottoms)]:
        write_table(root/f'{name}.csv', table)


def compare_ra(root, traces):
    overlap = []
    for (train, reset, order, start, method), a in traces.items():
        if method != 'A':
            continue
        r = traces[train, reset, order, start, 'R']
        row = dict(train_seed=train, reset_seed=reset, order=order, start=start)
        # 报警或拟合不同，实际采用值及行为仍可能相同。
        cos, sin, omega = (r['next_obs'].astype(float)-a['next_obs']).T
        diff = dict(h=r['model_gain']-a['model_gain'], u=r['u']-a['u'], reward=r['reward_cmd']-a['reward_cmd'],
                    cos=cos, sin=sin, omega=omega)
        same = np.ones(len(cos), bool)
        for name, values in diff.items():
            same &= values == 0
            row[f'{name}_same'] = (values == 0).sum()
            row[f'first_{name}_diff_t'] = first(values != 0)
            row[f'max_abs_{name}_diff'] = abs(values).max()
        t = first(~same)
        for name, z in [('R', r), ('A', a)]:
            for k in ('eligible', 'triggered', 'estimated', 'model_gain', 'u'):
                row[f'{name}_{k}_at_diff'] = z[k][t] if t is not None else None
        overlap.append(dict(**row, same_steps=same.sum(), same_rate=same.mean(), identical=int(same.all()),
                            first_diff_t=t, monitor_ms_diff=(r['monitor_ms']-a['monitor_ms']).mean(),
                            estimate_diff=int(r['estimated'].sum())-int(a['estimated'].sum()),
                            mean_ms_diff=(r['latency_ms']-a['latency_ms']).mean()))
    write_table(root/'ra_overlap.csv', overlap)


def report(root, traces):
    trains = sorted({key[0] for key in traces})
    resets = sorted({key[1] for key in traces})
    assert traces.keys() == set(product(trains, resets, ORDERS, STARTS, 'BMAR'))
    details = summarize(root, traces)
    paired_tables(root, details, trains, resets)
    compare_ra(root, traces)
