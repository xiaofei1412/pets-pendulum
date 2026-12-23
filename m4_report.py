"""M4 离线控制对照。按模型配对，等价引用不进入回合数或步数。"""

import csv
from collections import defaultdict

import numpy as np

from control_report import check_trace, first, timing
from formal import equivalent, read_json, rows
from m3_report import group_stats, pair_stats
from report import PERIODS, metrics, write_table


def read_traces(m3_dirs, m4_dirs, aliases):
    traces, trains = {}, []
    for old, new in zip(m3_dirs, m4_dirs, strict=True):
        c = read_json(new/'manifest.json')['config']
        train = c['train_seed']
        trains.append(train)
        if len(trains) == 1:
            resets = c['eval_seeds']
        assert resets == c['eval_seeds']
        for folder in (old, new):
            for r in rows(folder/'episodes.csv'):
                method = r['method']
                if folder == old and (r['phase'] != 'eval' or method != 'B'):
                    continue
                gain, reset, planner = float(r['gain']), int(r['reset_seed']), int(r['planner_seed'])
                assert r['phase'] == 'eval' and r['status'] == 'completed'
                assert int(r['train_seed']) == train and int(r['checkpoint_step']) == c['checkpoints'][-1]
                assert (folder == old) == (method == 'B' and train == planner)
                key = train, planner, gain, method, reset
                assert key not in traces
                with np.load(folder/r['trajectory']) as f:
                    z = dict(f, trajectory=f"{folder.name}/{r['trajectory']}")
                assert np.all(z['train_seed'] == train) and np.all(z['planner_seed'] == planner)
                check_trace(z, r, gain, method, c)
                traces[key] = z
    refs = []
    for r in aliases:
        s, g, m, reset = int(r['train_seed']), float(r['gain']), r['method'], int(r['reset_seed'])
        source = equivalent(m, g)
        assert r['phase'] == 'eval' and int(r['checkpoint_step']) == c['checkpoints'][-1]
        assert s == int(r['planner_seed']) and source == r['source_method'] != m
        refs.append(dict(r, trajectory=traces[s, s, g, source, reset]['trajectory'], new_steps=0))
    expected = {(s, g, r) for s in trains for g in (1., .8) for r in resets}
    assert len(refs) == len(expected)
    assert {(int(r['train_seed']), float(r['gain']), int(r['reset_seed'])) for r in refs} == expected
    return traces, trains, resets, refs


def gate_stats(steps, eligible, triggered, estimated, corrected):
    # 触发可能发生在低激励窗口。仅合格且触发才估计，估计可能仍取 1。
    return dict(eligible=eligible, triggered=triggered, estimated=estimated, corrected=corrected,
                eligible_rate=eligible/steps if eligible is not None else None,
                trigger_rate=triggered/steps if triggered is not None else None,
                estimate_rate=estimated/steps if estimated is not None else None,
                correction_rate=corrected/steps,
                eligible_trigger_rate=estimated/eligible if eligible else None,
                eligible_estimate_rate=estimated/eligible if eligible else None,
                eligible_correction_rate=corrected/eligible if eligible else None)


def summarize(root, traces):
    details, groups = [], []
    for period, (lo, hi) in PERIODS.items():
        buckets = defaultdict(list)
        for (train, planner, gain, method, reset), z in traces.items():
            stream = 'main' if train == planner else 'second'
            d = metrics(z, lo, hi)
            d.update(timing(z['latency_ms'][None, lo:hi], lo))
            bottom = np.flatnonzero(z['bottom'][lo:hi]) + lo + 1
            adaptive = method in ('A', 'D', 'R')
            counts = []
            for flag, event in [('eligible', 'eligible'), ('triggered', 'trigger'), ('estimated', 'estimate')]:
                counts.append(z[flag][lo:hi].sum() if adaptive else None)
                d[f'first_{event}_t'] = first(z[flag]) if adaptive else None
            changed = z['model_gain'] != 1
            d.update(gate_stats(hi-lo, *counts, changed[lo:hi].sum()))
            # 首次时刻与连续稳定均针对完整回合。过底用后继状态编号，决策 t 从零起。
            row = dict(stream=stream, train_seed=train, planner_seed=planner, gain=gain, method=method,
                       reset_seed=reset, trajectory=z['trajectory'], period=period,
                       success=int(d['hold_step'] is not None), bottom_count=len(bottom), bottom_steps=bottom.tolist(),
                       first_correction_t=first(changed), monitor_ms=z['monitor_ms'][lo:hi].mean() if adaptive else None,
                       **d)
            details.append(row)
            for seed in (train, 'all'):
                buckets[stream, gain, method, seed].append((row, z))
        for (stream, gain, method, seed), runs in buckets.items():
            stats = group_stats(runs, lo, hi)
            counts = [sum(r[k] for r, _ in runs) if runs[0][0][k] is not None else None
                      for k in ('eligible', 'triggered', 'estimated', 'corrected')]
            monitor = np.mean([r['monitor_ms'] for r, _ in runs]) if method in ('A', 'D', 'R') else None
            groups.append(dict(stream=stream, gain=gain, method=method, train_seed=seed, period=period,
                               monitor_ms=monitor, **stats, **gate_stats(stats['steps'], *counts)))
    write_table(root/'metrics.csv', details)
    write_table(root/'groups.csv', groups)
    with (root/'failures.csv').open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=details[0])
        writer.writeheader()
        writer.writerows(r for r in details if r['period'] == 'all' and not r['success'])


def sensitivity(key, batch, x, trains, resets, omitted, bottoms):
    bounds = {}
    for axis, (field, seeds) in enumerate([('train_seed', trains), ('reset_seed', resets)]):
        # 去初态时同时去掉所有模型的同一列。
        means = [np.delete(x, i, axis=axis).mean(1).mean() for i in range(len(seeds))]
        for seed, mean in zip(seeds, means):
            omitted.append(dict(**key, omitted_field=field, omitted_seed=seed, mean=mean))
        bounds[f'omit_{field}_min'], bounds[f'omit_{field}_max'] = min(means), max(means)
    for label in ('fewer', 'same', 'more'):
        y = np.array([r['delta'] for r in batch if r['bottom_class'] == label])
        bottoms.append(dict(**key, bottom_class=label, n=y.size, delta_sum=y.sum(), abs_delta_sum=abs(y).sum()))
    return bounds


def paired_tables(root, traces, trains, resets):
    pairs, by_seed, pooled, omitted, bottoms = [], [], [], [], []
    streams = defaultdict(dict)
    main = ['R-B', 'A-B', 'D-B', 'K-B', 'R-A', 'R-D']
    for stream, gain in [('main', 1.), ('main', .8), ('main', .6), ('second', .8)]:
        planners = trains if stream == 'main' else trains[1:] + trains[:1]
        for contrast in main if stream == 'main' else ['R-B']:
            left, right = [equivalent(m, gain) for m in contrast.split('-')]
            normal = gain == 1 and right == 'B'
            for period, (lo, hi) in PERIODS.items():
                key = dict(stream=stream, gain=gain, contrast=contrast, period=period)
                batch = []
                for train, planner in zip(trains, planners):
                    for reset in resets:
                        a, b = (traces[train, planner, gain, m, reset] for m in (left, right))
                        ja, jb = (z['reward_cmd'][lo:hi].sum() for z in (a, b))
                        na, nb = (int(z['bottom'].sum()) for z in (a, b))
                        batch.append(dict(**key, train_seed=train, planner_seed=planner, reset_seed=reset,
                                          left_return=ja, right_return=jb, delta=ja-jb,
                                          normal_extra_loss=jb-ja if normal else None,
                                          left_bottoms_full=na, right_bottoms_full=nb,
                                          bottom_class='fewer' if na < nb else 'more' if na > nb else 'same'))
                        if period == 'all' and gain == .8 and contrast == 'R-B':
                            for name, value in [('delta', ja-jb), ('bottom_delta', na-nb), ('planner_seed', planner)]:
                                streams[train, reset][f'{stream}_{name}'] = value
                pairs.extend(batch)
                x = np.array([r['delta'] for r in batch]).reshape(len(trains), len(resets))
                for train, planner, y in zip(trains, planners, x):
                    by_seed.append(dict(**key, train_seed=train, planner_seed=planner, **pair_stats([y]),
                                        normal_extra_loss=-y.mean() if normal else None))
                means = x.mean(1)
                bounds = sensitivity(key, batch, x, trains, resets, omitted, bottoms) if period == 'all' else {}
                pooled.append(dict(**key, **pair_stats(x), seed_median=np.median(means),
                                   normal_extra_loss=-means.mean() if normal else None,
                                   seeds_positive=(means > 0).sum(), seeds_zero=(means == 0).sum(),
                                   seeds_negative=(means < 0).sum(), **bounds))
    changes = []
    for (train, reset), row in streams.items():
        a, b = row['main_delta'], row['second_delta']
        changes.append(dict(train_seed=train, reset_seed=reset, **row, sign_changed=int(np.sign(a) != np.sign(b)),
                            sign_reversed=int(a*b < 0), delta_change=b-a))
    for name, table in [('paired', pairs), ('by_seed', by_seed), ('pooled', pooled),
                        ('leave_one_out', omitted), ('bottoms', bottoms), ('streams', changes)]:
        write_table(root/f'{name}.csv', table)


def compare_ra(root, traces):
    steps, overlap = [], []
    for (s, p, g, method, reset), a in traces.items():
        if method != 'A':
            continue
        r = traces[s, p, g, 'R', reset]
        key = dict(train_seed=s, planner_seed=p, gain=g, reset_seed=reset)
        # 后继状态含最后一步；直接比较观测向量，避免角度回绕造成伪差。
        cos, sin, omega = (r['next_obs'].astype(float) - a['next_obs']).T
        diff = dict(h=r['model_gain']-a['model_gain'], u=r['u']-a['u'], reward=r['reward_cmd']-a['reward_cmd'],
                    cos=cos, sin=sin, omega=omega)
        for t in range(len(cos)):
            steps.append(dict(**key, t=t, **{f'delta_{k}': v[t] for k, v in diff.items()}))
        same = np.ones(len(cos), bool)
        for name, values in diff.items():
            same &= values == 0
            key[f'{name}_same'] = (values == 0).sum()
            key[f'first_{name}_diff_t'] = first(values != 0)
            key[f'max_abs_{name}_diff'] = abs(values).max()
        overlap.append(dict(**key, same_steps=same.sum(), same_rate=same.mean(), identical=int(same.all()),
                            monitor_ms_diff=(r['monitor_ms']-a['monitor_ms']).mean(),
                            estimate_diff=int(r['estimated'].sum())-int(a['estimated'].sum()),
                            mean_ms_diff=(r['latency_ms']-a['latency_ms']).mean()))
    write_table(root/'ra_steps.csv', steps)
    write_table(root/'ra_overlap.csv', overlap)


def report(root, m3_dirs, m4_dirs, aliases):
    traces, trains, resets, refs = read_traces(m3_dirs, m4_dirs, aliases)
    write_table(root/'reuse.csv', refs)
    summarize(root, traces)
    paired_tables(root, traces, trains, resets)
    compare_ra(root, traces)
