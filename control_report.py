"""M2b 开发集闭环复算。主配对、交换规划随机流和传播消融分别汇总。"""

import csv
import hashlib
import json

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from adapt import signals
from plots import INK, MUTED, _axes
from report import PERIODS, metrics, write_table


SEEDS = (11, 12)
RESETS = range(1100, 1108)


def first(mask):
    times = np.flatnonzero(mask)
    return int(times[0]) if times.size else None


def check_trace(z, row, gain, method, config):
    u, obs, after = z['u'], z['obs'].astype(float), z['next_obs'].astype(float)
    assert len(u) == 200 and abs(u).max() <= 2 and np.all(z['gain'] == gain)
    assert np.isfinite(z['latency_ms']).all() and np.all(z['latency_ms'] > 0)
    assert not z['terminated'].any() and np.flatnonzero(z['truncated']).tolist() == [199]
    np.testing.assert_array_equal(obs[1:], after[:-1])
    np.testing.assert_array_equal(z['applied'], u.astype('f') * gain)
    # 包含初态及末态。用实际后继角速度核对每步短弧，再在未展开的角度上数过底。
    states = np.vstack((obs, after[-1]))
    theta = np.arctan2(states[:, 1], states[:, 0])
    steps = np.diff(np.unwrap(theta))
    np.testing.assert_allclose(steps, .05 * after[:, 2], atol=1e-6, rtol=0)
    assert abs(steps).max() < .401
    z['bottom'] = abs(np.diff(theta)) > np.pi
    cost = theta[:-1]**2 + .1 * obs[:, 2]**2
    np.testing.assert_allclose(z['reward_cmd'], -cost - .001*u**2, atol=1e-10, rtol=0)
    np.testing.assert_allclose(z['reward_env'], -cost - .001*z['applied']**2, atol=4e-6, rtol=0)
    total = metrics(z, 0, 200)
    for field in ('return_cmd', 'return_env'):
        assert abs(total[field] - float(row[field])) < 1e-8
    assert total['stable_last50'] == float(row['stable_fraction'])
    assert str(total['hold_step'] or '') == row['time_to_stable']
    if 'model_gain' not in z:  # v0.1 的 B 尚无此字段
        assert method == 'B' and 'trajectory' not in row
        z['model_gain'] = np.ones(200)
    if method in ('A', 'D', 'R'):
        replay = signals(after[:, 2], z['omega_bounded'], u)
        for name in ('D', 'R', 'C', 'eligible'):
            np.testing.assert_allclose(z[name], replay[name], atol=1e-10, rtol=0)
        expected = np.isfinite(z['R']) if method == 'A' else z[method] > config['threshold_' + method]
        np.testing.assert_array_equal(z['triggered'], expected)
        np.testing.assert_array_equal(z['estimated'], z['triggered'] & z['eligible'])
        np.testing.assert_array_equal(z['corrected'], z['model_gain'] != 1)
        assert np.all(z['estimate'][~z['estimated']] == 1)
        np.testing.assert_array_equal(z['model_gain'], z['estimate'])
    else:
        h = np.ones(200)
        if method == 'K':
            h[:] = gain  # 正式 K 从 t=0 知情，仅改变规划内的模型输入。
        elif method == 'K10':
            h[10:] = gain
        np.testing.assert_array_equal(z['model_gain'], h)


def read_traces(inputs):
    traces, streams, hashes = {}, {}, {}
    # 一个批次可含多个工况。换流时只核对规划所用的三条流，权重仍按训练种子核对。
    phases = ('run', 'shift', 'adaptive', 'swap', 'expect')
    for i, folder in enumerate(inputs):
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf8'))
        config = manifest['config']
        train = SEEDS[i % 2]
        phase = phases[i // 2]
        planner = config.get('planner_seed', train)
        assert manifest['phase'] == phase and planner in SEEDS
        assert (planner != train) == (phase == 'swap')
        assert manifest['status'] == 'completed' and config['train_seed'] == train
        if i < 2:
            hashes[train] = hashlib.sha256((folder / 'checkpoints/2000.pt').read_bytes()).hexdigest()
            streams[train] = manifest['seeds']['cem_assignment_noise']
        else:
            assert manifest['model_sha256'] == hashes[train]
        with (folder / 'episodes.csv').open(encoding='utf8') as f:
            for row in csv.DictReader(f):
                method, reset = row['method'], int(row['reset_seed'])
                if row['phase'] != 'eval' or method in ('U', 'K'):
                    continue
                gain = float(row.get('gain', 1))
                assert reset in RESETS and gain in (1., .8) and row['status'] == 'completed'
                assert int(row['train_seed']) == train and int(row['checkpoint_step']) == 2000
                assert row['scenario'] == ('normal' if gain == 1 else 'attenuated')
                assert manifest['seeds']['cem_assignment_noise'][str(reset)] == streams[planner][str(reset)]
                path = row.get('trajectory', f'eval/B_{reset}.npz')
                with np.load(folder / path) as data:
                    z = dict(data, path=f'{folder.name}/{path}')
                if i >= 4:
                    assert int(row['planner_seed']) == config['planner_seed'] and gain in config['gains']
                    assert np.all(z['train_seed'] == train) and np.all(z['planner_seed'] == planner)
                check_trace(z, row, gain, method, config)
                key = train, planner, gain, method, reset
                assert key not in traces
                traces[key] = z
    assert len(traces) == 160
    for (train, planner, gain, method, reset), z in traces.items():
        b = traces[train, planner, gain, 'B', reset]
        np.testing.assert_array_equal(z['obs'][0], traces[train, train, 1., 'B', reset]['obs'][0])
        if method in ('A', 'R', 'K10'):
            # 未真正改变动力学输入时，即使已报警或估计，也应保持整段 B 轨迹。
            stop = first(z['model_gain'] != 1)
            assert stop is None or stop >= 10
            for name in ('obs', 'u', 'applied', 'next_obs', 'reward_cmd', 'reward_env'):
                np.testing.assert_array_equal(z[name][:stop], b[name][:stop], err_msg=z['path'])
    return traces


def timing(ms, lo):
    # 对每个回合单独去掉 t=0，其他时段不截去首个样本。
    warm = ms[:, int(lo == 0):]
    return dict(mean_ms=ms.mean(), p50_ms=np.median(ms), p95_ms=np.percentile(ms, 95),
                mean_without_t0_ms=warm.mean(), p50_without_t0_ms=np.median(warm),
                p95_without_t0_ms=np.percentile(warm, 95))


def summarize_runs(root, traces):
    details, groups, rates = [], [], []
    flags = {'eligible': 'eligible', 'triggered': 'trigger', 'estimated': 'estimate', 'corrected': 'correction'}
    for train, planner, gain, method in sorted({k[:-1] for k in traces}):
        runs = [traces[train, planner, gain, method, s] for s in RESETS]
        adaptive = method in ('A', 'R')
        for period, (lo, hi) in PERIODS.items():
            key = dict(train_seed=train, planner_seed=planner, gain=gain, method=method, period=period)
            rows = []
            for reset, z in zip(RESETS, runs):
                d = metrics(z, lo, hi)
                d.update(timing(z['latency_ms'][None, lo:hi], lo))
                # 步数是穿过最低点后到达的状态编号，决策 t 则从 0 开始。
                bottoms = np.flatnonzero(z['bottom'][lo:hi]) + lo + 1
                d.update(bottom_count=len(bottoms), bottom_steps=bottoms.tolist(), success=int(bool(d['hold_step'])),
                         first_gain_change_t=first(z['model_gain'] != 1))
                for flag, event in flags.items():
                    d[flag] = z[flag][lo:hi].sum() if adaptive else None
                    d[f'first_{event}_t'] = first(z[flag]) if adaptive else None
                t = d['first_estimate_t']
                d['first_estimate'] = z['estimate'][t] if t is not None else None
                t = d['first_correction_t']
                d['first_correction_h'] = z['model_gain'][t] if t is not None else None
                d['estimate_at_10'] = z['estimate'][10] if adaptive and z['estimated'][10] else None
                d['monitor_ms'] = z['monitor_ms'][lo:hi].mean() if adaptive else None
                d['low_excitation'] = (z['C'][lo:hi] < .25).sum() if adaptive else None
                d['exact_estimates'] = (z['estimated'] & (z['estimate'] == gain))[lo:hi].sum() if adaptive else None
                rows.append(dict(**key, reset_seed=reset, trajectory=z['path'], **d))
            details.extend(rows)
            holds = [r['hold_step'] for r in rows if r['success']]
            means = ('return_cmd', 'return_env', 'stable_rate', 'stable_last50', 'saturation', 'rms_u',
                     'mean_abs_du', 'speed_boundary', 'mae_raw', 'mae_bounded', 'bottom_count', 'monitor_ms')
            avg = {k: np.mean([r[k] for r in rows]) if rows[0][k] is not None else None for k in means}
            counts = {k: sum(r[k] for r in rows) if adaptive else None
                      for k in (*flags, 'low_excitation', 'exact_estimates')}
            ms = np.stack([z['latency_ms'][lo:hi] for z in runs])
            groups.append(dict(**key, episodes=8, steps=ms.size, successes=len(holds), failures=8-len(holds),
                               success_rate=len(holds)/8, hold_median=np.median(holds) if holds else None,
                               first_holds=sum(r['first_hold_in_period'] for r in rows),
                               trigger_rate=counts['triggered']/ms.size if adaptive else None,
                               correction_rate=counts['corrected']/ms.size if adaptive else None,
                               eligible_trigger_rate=counts['estimated']/counts['eligible'] if counts['eligible'] else None,
                               **avg, **counts, **timing(ms, lo)))
            if method == 'R' and gain == .8 and period == 'all':
                rates.append(dict(train_seed=train, numerator=counts['estimated'], denominator=counts['eligible']))
    rates.append(dict(train_seed='pooled', numerator=sum(r['numerator'] for r in rates),
                      denominator=sum(r['denominator'] for r in rates)))
    for r in rates:
        r['trigger_rate'] = r['numerator'] / r['denominator'] if r['denominator'] else None
    rates.append(dict(train_seed='equal_seed_mean', numerator=None, denominator=None,
                      trigger_rate=np.mean([r['trigger_rate'] for r in rates[:2]])
                      if all(r['denominator'] for r in rates[:2]) else None))
    write_table(root / 'f_probability.csv', rates)
    write_table(root / 'metrics.csv', details)
    write_table(root / 'groups.csv', groups)
    return details


def paired_tables(root, traces, name, contrasts):
    """同一模型和规划流内作差。交换流按四个单元独立报告，绝不扩充模型样本量。"""
    pairs, summary, pooled, classes = [], [], [], []
    for gain, contrast in contrasts:
        left, right = contrast.split('-')
        for period, (lo, hi) in PERIODS.items():
            key = dict(gain=gain, contrast=contrast, period=period)
            batch = []
            for train in SEEDS:
                planners = SEEDS if name == 'swap' else (train,)
                for planner in planners:
                    rows = []
                    for reset in RESETS:
                        a, b = (traces[train, planner, gain, m, reset] for m in (left, right))
                        ja, jb = (z['reward_cmd'][lo:hi].sum() for z in (a, b))
                        na, nb = (z['bottom'].sum() for z in (a, b))
                        gap = abs(a['u'] - b['u'])
                        rows.append(dict(**key, train_seed=train, planner_seed=planner, reset_seed=reset,
                                         left_return=ja, right_return=jb, delta=ja-jb,
                                         normal_extra_loss=jb-ja if gain == 1 and right == 'B' else None,
                                         left_mean_ms=a['latency_ms'][lo:hi].mean(),
                                         right_mean_ms=b['latency_ms'][lo:hi].mean(),
                                         left_bottoms_full=na, right_bottoms_full=nb,
                                         bottom_class='fewer' if na < nb else 'more' if na > nb else 'same',
                                         first_action_diff_t=first(gap > 0), mean_abs_action_gap=gap[lo:hi].mean()))
                    batch.extend(rows)
                    summary.append(summarize_pairs(dict(**key, train_seed=train, planner_seed=planner), rows, classes))
            pairs.extend(batch)
            if name != 'swap':
                pooled.append(summarize_pairs(key, batch, classes))
    prefix = name + '_' if name else ''
    write_table(root / f'{prefix}paired.csv', pairs)
    write_table(root / f'{prefix}by_seed.csv', summary)
    if pooled:
        write_table(root / f'{prefix}pooled.csv', pooled)
    write_table(root / f'{prefix}bottoms.csv', classes)
    return [r for r in pairs if r['period'] == 'all']


def summarize_pairs(key, rows, classes):
    # 每行 8 个配对初态。合并时先对模型等权，同一次敏感性分析去掉两模型的同一初态。
    values = np.array([r['delta'] for r in rows]).reshape(-1, 8)
    by_reset = values.mean(axis=0)
    loo = (by_reset.sum() - by_reset) / 7
    field = 'leave_one_out_mean' if len(rows) == 8 else 'pooled_leave_one_out_mean'
    for row in rows:
        row[field] = loo[row['reset_seed'] - 1100]
    if key['period'] == 'all':
        for label in ('fewer', 'same', 'more'):
            y = [r['delta'] for r in rows if r['bottom_class'] == label]
            classes.append(dict(train_seed='pooled', planner_seed='matched') | key |
                           dict(bottom_class=label, n=len(y), delta_sum=sum(y), total_delta=values.sum(),
                                mean=np.mean(y) if y else None, median=np.median(y) if y else None))
    return dict(**key, n=len(rows), mean=values.mean(axis=1).mean(), median=np.median(values),
                normal_extra_loss=-values.mean() if rows[0]['normal_extra_loss'] is not None else None,
                positive=(values > 0).sum(), zero=(values == 0).sum(), negative=(values < 0).sum(),
                leave_one_out_min=loo.min(), leave_one_out_max=loo.max())


def plot_pairs(root, paired, swap):
    fig = Figure(figsize=(15, 10), dpi=150)
    FigureCanvasAgg(fig)
    fig.text(.055, .935, "Paired differences in 200-step command return", color=INK, weight="bold", size=20)
    fig.text(.055, .885, "Higher favors the first method. Colors show the training seed. "
             "The vertical scale is linear within ±1 and logarithmic beyond.", color=MUTED, size=12)
    axes = fig.subplots(3, 4, sharex=True, sharey=True)
    fig.subplots_adjust(left=.098, right=.975, bottom=.14, top=.805, hspace=.53, wspace=.12)
    panels = [(.8, ['A-B', 'R-B', 'R-A', 'A-K10']), (1., ['A-B', 'R-B', 'R-A', 'E-B'])]
    for i, (gain, contrasts) in enumerate(panels):
        axes[i, 0].set_ylabel(f'Gain {gain}', labelpad=14, color=INK, weight='bold')
        for ax, contrast in zip(axes[i], contrasts):
            ax.set_title(contrast.replace('-', ' − ').replace('E ', 'PE-E '), color=INK)
            for seed in SEEDS:
                points = [r for r in paired if r['gain'] == gain and r['contrast'] == contrast and r['train_seed'] == seed]
                dots(ax, points, seed)
    axes[2, 0].set_ylabel('Gain 0.8\nK10 − B', labelpad=14, color=INK, weight='bold')
    for j, ax in enumerate(axes[2]):
        train, planner = SEEDS[j // 2], SEEDS[j % 2]
        points = [r for r in swap if r['train_seed'] == train and r['planner_seed'] == planner]
        ax.set_title(f'Model {train}  /  planner {planner}', color=INK)
        dots(ax, points, train)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, bbox_to_anchor=(.975, .965), ncol=2)
    fig.text(.055, .06, "Reset seeds 1100–1107. The last row changes the planning stream with each model fixed.",
             size=11, color=MUTED)
    fig.text(.055, .023, f"Pendulum-v1    /    Development    /    {root.name}", color=MUTED)
    fig.savefig(root / 'figures' / 'paired.png')


def dots(ax, points, train):
    _axes(ax)
    ax.grid(axis='y', color='#E0E8EB')
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_yscale('symlog', linthresh=1)
    ax.yaxis.set_major_formatter('{x:g}')
    ax.set_xticks(RESETS, RESETS, fontsize=9)
    ax.tick_params(which='minor', length=0)
    ax.set_xlim(1099.5, 1107.5)
    offset, color, marker = (-.1, '#006E70', 'o') if train == 11 else (.1, '#B55422', 'D')
    if points[0]['contrast'] == 'K10-B':
        offset = 0
    ax.scatter([r['reset_seed'] + offset for r in points], [r['delta'] for r in points],
               color=color, marker=marker, s=38, zorder=3, label=f'Model {train}')


def plot_events(root, details):
    fig = Figure(figsize=(14, 7.5), dpi=155)
    FigureCanvasAgg(fig)
    fig.text(.055, .92, "Swing-up events at 80% actuator gain", size=20, color=INK, weight="bold")
    fig.text(.055, .86, "Markers use state indices. A gain change at t affects the next state. "
             "Values at right are full command returns.", color=MUTED, size=12)
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.93, top=.75, bottom=.19, wspace=.31, hspace=.28)
    methods = ['B', 'K10', 'A', 'R']
    lookup = {(r['train_seed'], r['reset_seed'], r['method']): r for r in details
              if r['period'] == 'all' and r['gain'] == .8 and r['train_seed'] == r['planner_seed']}
    for i, train in enumerate(SEEDS):
        axes[i, 0].set_ylabel(f'Train seed {train}', color=INK, weight='bold', labelpad=14)
        for ax, reset in zip(axes[i], (1100, 1101, 1104)):
            _axes(ax)
            ax.set(xlim=(-4, 204), ylim=(3.5, -.5), xticks=[0, 50, 100, 150, 200])
            ax.set_yticks(range(4), methods)
            ax.grid(axis='y', color='#E0E8EB')
            if not i:
                ax.set_title(f'Reset {reset}', pad=12, color=INK, weight='bold')
            for y, method in enumerate(methods):
                r = lookup[train, reset, method]
                steps = r['bottom_steps']
                ax.plot(steps, [y]*len(steps), 'o', mfc='none', mec='#B55422', mew=2, ms=8, label='Bottom crossing')
                if r['first_gain_change_t'] is not None:
                    ax.plot(r['first_gain_change_t'], y - .28, 'v', color='#6255A5', ms=7, label='First model gain ≠ 1')
                if r['hold_step'] is not None:
                    ax.plot(r['hold_step'], y, '*', color='#006E70', ms=14, label='First 20-step hold completed')
                ax.text(1.04, y, f"{r['return_cmd']:.1f}", transform=ax.get_yaxis_transform(), va='center', color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc='lower center', bbox_to_anchor=(.5, .061), ncol=3, frameon=False)
    fig.text(.055, .025, f"Pendulum-v1    /    Development    /    {root.name}", color=MUTED)
    fig.savefig(root / 'figures' / 'events.png')


def report(root, inputs):
    traces = read_traces(inputs)
    details = summarize_runs(root, traces)
    main = [(g, c) for g in (1., .8) for c in ('A-B', 'R-B', 'R-A')] + [(.8, 'A-K10')]
    paired = paired_tables(root, traces, '', main)
    swap = paired_tables(root, traces, 'swap', [(.8, 'K10-B')])
    expect = paired_tables(root, traces, 'expect', [(1., 'E-B')])
    (root / 'figures').mkdir()
    plot_pairs(root, paired + expect, swap)
    plot_events(root, details)
