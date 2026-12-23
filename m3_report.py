"""M3 离线回报、固定初态学习曲线与正式 B 配对。"""

import csv
import json
from collections import defaultdict

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from control_report import check_trace, timing
from plots import INK, MUTED, _axes
from report import PERIODS, metrics, write_table


def read_model(folder, initial):
    m = json.loads((folder / 'manifest.json').read_text(encoding='utf8'))
    assert m['status'] == 'completed'
    c = m['config']
    train, final = c['train_seed'], c['checkpoints'][-1]
    # 快照步数表示该回合开始时模型已见的训练步数。U 不依赖模型。
    expected = {('train', i*c['steps'], 1., 'B' if i else 'U', s)
                for i, s in enumerate(m['seeds']['train'])}
    expected.update(('early', k, 1., 'B', s) for k in c['checkpoints'][:-1] for s in c['early_seeds'])
    expected.update(('calibration', final, 1., 'B', s) for s in c['calibration_seeds'])
    expected.update(('eval', 0, 1., 'U', s) for s in c['eval_seeds'])
    expected.update(('eval', final, g, 'B', s) for g in c['gains'] for s in c['eval_seeds'])
    records = {}
    with (folder / 'episodes.csv').open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            assert row['status'] == 'completed' and int(row['train_seed']) == int(row['planner_seed']) == train
            phase, step = row['phase'], int(row['checkpoint_step'])
            gain, method, reset = float(row['gain']), row['method'], int(row['reset_seed'])
            key = phase, step, gain, method, reset
            assert key in expected and key not in records, (train, key)
            with np.load(folder / row['trajectory']) as data:
                z = dict(data, trajectory=f"{folder.name}/{row['trajectory']}")
            assert np.all(z['train_seed'] == train) and np.all(z['planner_seed'] == train)
            z['u'] = z['u'].astype(float)  # 随机命令按原记录精度升到双精度后核对命令计费。
            check_trace(z, row, gain, method, c)
            np.testing.assert_array_equal(z['obs'][0], initial.setdefault(reset, z['obs'][0]))
            records[key] = z
    assert expected == records.keys(), expected - records.keys()
    return c, records


def group_stats(rows, lo, hi):
    holds = [r['hold_step'] for r, _ in rows if r['success']]
    ms = np.stack([z['latency_ms'][lo:hi] for _, z in rows])
    fields = ('return_cmd', 'return_env', 'stable_rate', 'stable_last50', 'saturation',
              'rms_u', 'mean_abs_du', 'speed_boundary', 'mae_raw', 'mae_bounded', 'bottom_count')
    means = {f: np.mean([r[f] for r, _ in rows]) if rows[0][0][f] is not None else None for f in fields}
    return dict(episodes=len(rows), steps=ms.size, successes=len(holds), failures=len(rows)-len(holds),
                success_rate=len(holds)/len(rows), hold_median=np.median(holds) if holds else None,
                first_holds=sum(r['first_hold_in_period'] for r, _ in rows), **means, **timing(ms, lo))


def pair_stats(values):
    # 每行是一个训练种子的完整配对。先对初态求均值，跨模型时等权。
    x = np.asarray(values)
    return dict(n=x.size, mean=x.mean(1).mean(), median=np.median(x),
                positive=(x > 0).sum(), zero=(x == 0).sum(), negative=(x < 0).sum())


def plot_learning(root, steps, seeds, resets, curves):
    fig = Figure(figsize=(10, 5.8), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    fig.subplots_adjust(left=.11, right=.8, bottom=.21, top=.78)
    _axes(ax)
    ax.grid(axis='y', color='#E0E8EB')
    for seed, ys in zip(seeds, curves):
        ax.plot(steps, ys, 'o-', label=str(seed), alpha=.72, lw=1.5, ms=4)
    ax.plot(steps, np.mean(curves, 0), 'o-', label='Mean', color=INK, lw=3)
    ax.set(xticks=steps, xlabel='Training interactions', ylabel='Mean 200-step command return')
    ax.legend(title='Training seed', loc='center left', bbox_to_anchor=(1.03, .5), frameon=False)
    fig.text(.07, .91, 'PETS learning curve on fixed initial states', size=19, weight='bold', color=INK)
    fig.text(.07, .85, 'Normal actuator    /    B    /    Reset seeds ' + ', '.join(map(str, resets)), color=MUTED)
    fig.text(.07, .045, f'Pendulum-v1    /    Independent evaluation    /    {root.name}', color=MUTED)
    fig.savefig(root / 'learning.png')


def report(root, inputs):
    initial, models = {}, {}
    details, groups, pairs, by_seed, pooled, learning = [], [], [], [], [], []
    for folder in inputs:
        c, traces = read_model(folder, initial)
        assert c['train_seed'] not in models
        layout = c['checkpoints'], c['eval_seeds'], c['early_seeds'], c['gains'], c['calibration_seeds']
        if not models:
            common = layout
        assert layout == common
        models[c['train_seed']] = traces
    steps, resets, early, gains, _ = common
    final = steps[-1]
    for period, (lo, hi) in PERIODS.items():
        buckets = defaultdict(list)
        scores = {}
        for train, traces in models.items():
            for (phase, step, gain, method, reset), z in traces.items():
                d = metrics(z, lo, hi)
                bottoms = np.flatnonzero(z['bottom'][lo:hi]) + lo + 1
                row = dict(phase=phase, train_seed=train, planner_seed=train, checkpoint_step=step,
                           gain=gain, method=method, reset_seed=reset, trajectory=z['trajectory'],
                           period=period, success=int(d['hold_step'] is not None),
                           bottom_count=len(bottoms), bottom_steps=bottoms.tolist(), **d)
                details.append(row)
                # 完整矩阵中每个种子在同组内回合数相同。耗时分位数对该组所有决策计算。
                for seed in (train, 'all'):
                    buckets[phase, step, gain, method, seed].append((row, z))
                if phase in ('early', 'eval'):
                    scores[train, step, gain, method, reset] = d['return_cmd']
        for (phase, step, gain, method, seed), rows in buckets.items():
            groups.append(dict(phase=phase, checkpoint_step=step, gain=gain, method=method,
                               train_seed=seed, period=period, **group_stats(rows, lo, hi)))
        for gain in gains:
            ref, k = ('U', 0) if gain == 1 else ('B', final)
            key = dict(contrast=f'B({gain:g})-{ref}(1)', period=period)
            values = []
            for train in models:
                deltas = []
                for reset in resets:
                    left = scores[train, final, gain, 'B', reset]
                    right = scores[train, k, 1., ref, reset]
                    pairs.append(dict(**key, train_seed=train, planner_seed=train, reset_seed=reset,
                                      left_return=left, right_return=right, delta=left-right))
                    deltas.append(left-right)
                by_seed.append(dict(**key, train_seed=train, **pair_stats([deltas])))
                values.append(deltas)
            pooled.append(dict(**key, **pair_stats(values)))
        if period == 'all':
            # 末点从最终正常 B 提取相同初态，不能混入后四个初态或训练回报。
            curves = [[np.mean([scores[s, k, 1., 'B', r] for r in early]) for k in steps] for s in models]
            for seed, curve in zip([*models, 'all'], [*curves, np.mean(curves, 0)]):
                for step, score in zip(steps, curve):
                    learning.append(dict(train_seed=seed, checkpoint_step=step, reset_seeds=early,
                                         phase='eval' if step == final else 'early', return_cmd=score))
    for name, rows in [('metrics', details), ('groups', groups), ('paired', pairs),
                       ('by_seed', by_seed), ('pooled', pooled), ('learning', learning)]:
        write_table(root / f'{name}.csv', rows)
    plot_learning(root, steps, models, early, curves)
