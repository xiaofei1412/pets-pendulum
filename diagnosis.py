"""Offline calibration, warning scores and one-step forecasts on fixed B trajectories."""

import csv
import hashlib
import json

import numpy as np
import torch
from matplotlib.figure import Figure

from adapt import GRID, WINDOW, fit, predictions, signals
from model import Ensemble
from report import PERIODS, write_table


def manifest(folder):
    return json.loads((folder / 'manifest.json').read_text(encoding='utf8'))


def read_b(folder, seed, gain, digest, calibration=False):
    meta = manifest(folder)
    assert meta['status'] == 'completed' and meta['config']['train_seed'] == seed
    config = meta['config']
    if calibration or gain != 1 or 'calibration_seeds' in config:
        assert meta['model_sha256'] == digest
    phase = 'calibration' if calibration else 'eval'
    # 旧开发批次的校准初态单独保存在其 eval_seeds 中。
    resets = config['eval_seeds']
    if calibration:
        resets = config.get('calibration_seeds', resets)
    runs = {}
    with (folder / 'episodes.csv').open(encoding='utf8') as stream:
        for row in csv.DictReader(stream):
            if (row['phase'] != phase or row['method'] != 'B'
                    or float(row.get('gain', 1.)) != gain or int(row['checkpoint_step']) != 2000):
                continue
            reset = int(row['reset_seed'])
            assert reset not in runs and int(row['train_seed']) == seed
            assert row['status'] == 'completed'
            assert int(row.get('planner_seed', seed)) == seed
            path = row.get('trajectory', f'eval/B_{reset}.npz')
            with np.load(folder / path) as data:
                z = dict(data)
            assert len(z['u']) == 200 and np.all(z['gain'] == gain)
            assert not z['terminated'].any() and np.flatnonzero(z['truncated']).tolist() == [199]
            if 'model_gain' in z:
                assert np.all(z['model_gain'] == 1.)
            np.testing.assert_array_equal(z['obs'][1:], z['next_obs'][:-1])
            runs[reset] = z
    assert sorted(runs) == sorted(resets)
    return [runs[r] for r in resets]


def logged(z, bounded):
    # 诊断信号沿用当步的原始成员输出，避免批量重算引入舍入差异。
    raw = z['obs'][:, 2:3].astype(float) + z['delta_mean'][:, :, 1]
    points = raw.clip(-8, 8) if bounded else raw
    return signals(z['next_obs'][:, 2].astype(float), points, z['u'])


def calibrate(runs, seed, bounded, rows):
    data = [logged(z, bounded) for z in runs]
    limits = {}
    for name in 'DRCde':
        # 历史信号只在合格窗口上标定，单步事件则使用所有正常转移。
        values = np.concatenate([s[name][s['eligible']] if name.isupper() else s[name] for s in data])
        q = .5 if name == 'd' else .95
        limit = float(np.quantile(values, q, method='linear'))
        limits[name] = limit
        hits = values <= limit if name == 'd' else values > limit
        rows.append(dict(train_seed=seed, bounded=bounded, signal=name, q=q, method='linear',
                         threshold=limit, n=len(values), duplicates=len(values) - len(np.unique(values)),
                         at_threshold=(values == limit).sum(), hits=hits.sum(), rate=hits.mean()))
    return limits


def forecast(model, runs):
    obs = np.concatenate([z['obs'] for z in runs]).astype(float)
    u = np.concatenate([z['u'] for z in runs]).astype(float)
    raw = predictions(model, obs, u).reshape(len(runs), 200, len(GRID), -1)
    for z, pred in zip(runs, raw):
        logged_raw = z['obs'][:, 2:3].astype(float) + z['delta_mean'][:, :, 1]
        np.testing.assert_allclose(pred[:, 0], logged_raw, rtol=0, atol=1e-5)
    return raw


def replay(raw, runs, gain, limits, bounded):
    # 同一批量复算三个预测，g 只索引知情对照，不传给历史估计器。
    known = np.flatnonzero(GRID == gain)[0]
    out = []
    for z, pred in zip(runs, raw):
        s = logged(z, bounded)
        after = z['next_obs'].astype(float)
        omega = after[:, 2]
        mean = (pred.clip(-8, 8) if bounded else pred).mean(-1)
        # 重置后逐回合独立拟合。fit 的第 0 项只使用 t=0..9，用于 t=10 的命令。
        h = np.ones(len(omega))
        h[WINDOW:] = fit(omega[:, None] - mean)
        h[~s['eligible']] = 1.
        chosen = np.abs(h[:, None] - GRID).argmin(1)
        # 后继姿态仅用于事后描述，不参与低分歧标签、阈值、触发或拟合。
        stable = (abs(np.arctan2(after[:, 1], after[:, 0])) <= np.pi / 12) & (abs(omega) <= 1)
        s.update(t=np.arange(len(h)), u=z['u'], reward_cmd=z['reward_cmd'], omega_next=omega,
                 stable_next=stable,
                 boundary=abs(omega) == 8, low=s['d'] <= limits['d'], large=s['e'] > limits['e'],
                 h=h, corrected=h != 1., pred_B=mean[:, 0], pred_fit=mean[np.arange(len(h)), chosen],
                 pred_known=mean[:, known], mean_logged=omega - s['residual'])
        for name in 'DRC':
            s['alarm_' + name] = s[name] > limits[name]
        for name in 'DR':
            s['correct_' + name] = s['alarm_' + name] & s['corrected']
        out.append(s)
    return {k: np.concatenate([s[k] for s in out]) for k in out[0]}


def shadow(data, gain):
    """可用历史从 t=10 开始。按相同输入比较 h=1、历史拟合和已知增益。"""
    h = data['h'].reshape(-1, 200)
    errors = np.stack([abs(data['pred_' + k] - data['omega_next']) for k in ('B', 'fit', 'known')])
    errors = errors.reshape(3, -1, 200)
    result = {}
    for label, sl in [('all', slice(10, 200)), ('early', slice(10, 50)), ('late', slice(50, 200))]:
        delta = abs(h[:, sl] - gain)
        e = errors[:, :, sl]
        result[label] = dict(eligible=int(data['eligible'].reshape(h.shape)[:, sl].sum()),
                             windows=delta.size, exact=int((delta == 0).sum()),
                             within_005=int((delta < .050001).sum()), h_mae=delta.mean(),
                             mae_B_fit_known=e.mean((1, 2)).tolist(),
                             rmse_B_fit_known=np.sqrt((e**2).mean((1, 2))).tolist())
    result['initial_h'] = h[:, 10].tolist()
    result['exact_early_by_reset'] = (h[:, 10:50] == gain).sum(1).tolist()
    for key, e in zip(('B', 'fit', 'known'), errors):
        result[f'mae_{key}_early'] = e[:, 10:50].mean(1).tolist()
    return result


def ratio(n, d):
    return n / d if d else None


def warning_metrics(y, score, alarm):
    """阈值分类和完整 PR 曲线。相同分数同时纳入，未定义的比率在 CSV 留空。"""
    n, positives = len(y), y.sum()
    hits, alerts = (y & alarm).sum(), alarm.sum()
    negatives, fp = n - positives, alerts - hits
    base, recall, fpr = ratio(positives, n), ratio(hits, positives), ratio(fp, negatives)
    auc = ap = None
    if positives:
        order = np.argsort(-score)
        ends = np.flatnonzero(np.r_[np.diff(score[order]) != 0, True])
        tp = np.cumsum(y[order])[ends]
        curve_r, curve_p = np.r_[0., tp / positives], np.r_[1., tp / (ends + 1)]
        auc = np.trapezoid(curve_p, curve_r)
        ap = np.dot(np.diff(curve_r), curve_p[1:])
    # 只有正例时 PR 面积恒为 1，保留原曲线值但标记无区分价值，不比较 AP 差。
    both = 0 < positives < n
    return dict(n=n, positives=positives, prevalence=base, alarms=alerts,
                alarm_rate=ratio(alerts, n), tp=hits, fp=fp, fn=positives-hits, tn=negatives-fp,
                recall=recall, precision=ratio(hits, alerts) if positives else None,
                fpr=fpr, pr_auc=auc, average_precision=ap, has_both_classes=both,
                constant_alarm=(alerts in (0, n)) if n else None,
                ap_minus_prevalence=ap-base if both else None,
                recall_minus_fpr=recall-fpr if both else None)


def summarize(data, key, events, warnings, posture):
    periods = {**PERIODS, 't10': (10, 11)}
    for reset in ['all', *np.unique(data['reset_seed'])]:
        for period, (lo, hi) in periods.items():
            take = (data['t'] >= lo) & (data['t'] < hi)
            if reset != 'all':
                take &= data['reset_seed'] == reset
            s = {k: v[take] for k, v in data.items()}
            ids = dict(**key, reset_seed=reset, period=period)
            low, large, ok = s['low'], s['large'], s['eligible']
            d, r = s['alarm_D'] & ok, s['alarm_R'] & ok
            event = low & large
            blind = event.sum()
            for stable in (True, False):
                mask = s['stable_next'] == stable
                n, count, nlow = mask.sum(), (mask & event).sum(), (mask & low).sum()
                posture.append(dict(**ids, stable_next=stable, steps=n, low=nlow, low_large=count,
                                    low_large_rate=ratio(count, n), large_given_low=ratio(count, nlow)))
            row = dict(**ids, steps=len(ok), return_cmd=s['reward_cmd'].sum(),
                       low=low.sum(), large=large.sum(), low_large=blind,
                       low_large_rate=blind / len(ok), large_given_low=ratio(blind, low.sum()),
                       stable_next_rate=s['stable_next'].mean(),
                       stable_given_low_large=ratio((s['stable_next'] & event).sum(), blind),
                       boundary=s['boundary'].sum(), boundary_rate=s['boundary'].mean(),
                       eligible=ok.sum(), coverage=ok.mean(), low_excitation=((s['t'] >= 10) & ~ok).sum(),
                       D_alerts=d.sum(), R_alerts=r.sum(), C_alerts=(s['alarm_C'] & ok).sum(),
                       both=(d & r).sum(), both_hits=(d & r & large).sum(),
                       D_only_hits=(d & ~r & large).sum(), R_only_hits=(~d & r & large).sum(),
                       exact=((s['h'] == key['gain']) & ok).sum(), corrected=s['corrected'].sum(),
                       correct_D=s['correct_D'].sum(), correct_R=s['correct_R'].sum())
            for method in ('B', 'fit', 'known'):
                error = s['omega_next'] - s['pred_' + method]
                row['mae_' + method] = abs(error).mean()
                row['rmse_' + method] = np.sqrt(np.mean(error**2))
            events.append(row)
            if hi <= 10:
                continue  # 前十步没有历史，不把它们算成未命中的预警。
            for subset, mask in [('eligible', ok), ('low', ok & low), ('history', s['t'] >= 10),
                                 ('interior', ok & ~s['boundary'])]:
                scores = {k: warning_metrics(large[mask], s[k][mask], s['alarm_' + k][mask])
                          for k in 'DRC'}
                ap = {k: v['average_precision'] for k, v in scores.items()}
                for name, stats in scores.items():
                    both = stats['has_both_classes']
                    warnings.append(dict(**ids, subset=subset, signal=name, **stats,
                                         ap_R_minus_D=ap['R']-ap['D'] if both else None,
                                         ap_R_minus_C=ap['R']-ap['C'] if both else None))


def scatter(root, traces, limits):
    rows, cols = len(limits), len(traces) // len(limits)
    fig = Figure(figsize=(5.3 * cols, 3.2 * rows + 1), layout='constrained')
    axes = fig.subplots(rows, cols, sharex=True, sharey=True, squeeze=False)
    for ax, ((seed, gain), s) in zip(axes.flat, traces.items()):
        q = limits[str(seed)]
        blind = s['low'] & s['large']
        ax.axvline(q['d'], color='#537384', ls='--', lw=1)
        ax.axhline(q['e'], color='#537384', ls='--', lw=1)
        ax.scatter(s['d'], s['e'], s=9, c='#136a89', alpha=.33, linewidths=0)
        ax.scatter(s['d'][blind], s['e'][blind], s=11, c='#d04c25', alpha=.7, linewidths=0)
        ax.set_title(f"Seed {seed}    g = {gain:.1f}      {blind.sum()} / {len(blind)}  ({blind.mean():.1%})",
                     loc='left', fontsize=12)
        # 保留因速度限幅出现的精确零值。
        ax.set_xscale('symlog', linthresh=.0001)
        ax.set_yscale('symlog', linthresh=.0001)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Low disagreement and large error on B trajectories (orange)\n'
                 'Dashed lines mark the normal calibration median of d and 95th percentile of e')
    fig.supxlabel('Ensemble disagreement d (rad/s)')
    fig.supylabel('Absolute error e (rad/s)')
    fig.savefig(root / 'scatter.png', dpi=160)


def diagnose(root, inputs):
    """开发数据按正常、衰减、校准三组目录传入，组内按相同训练种子排序。"""
    n = len(inputs) // 3
    assert n and len(inputs) == 3 * n
    diagnose_batches(root, [(inputs[i], inputs[2*n+i], {1.: inputs[i], .8: inputs[n+i]})
                            for i in range(n)])


def formal_diagnose(root, inputs):
    """每个模型从自身的正常校准轨迹确定阈值，只在最终快照的 B 上计分。"""
    batches = []
    for folder in inputs:
        meta = manifest(folder)
        c = meta['config']
        assert meta['protocol'] == 'v1.0'
        assert not set(c['calibration_seeds']).intersection(c['eval_seeds'])
        batches.append((folder, folder, {gain: folder for gain in c['gains']}))
    diagnose_batches(root, batches)


def diagnose_batches(root, batches):
    calibration, steps, events, warnings, posture = [], [], [], [], []
    thresholds, forecasts, traces = {}, {}, {}
    for normal, calibration_dir, scenarios in batches:
        c = manifest(normal)['config']
        seed, resets = c['train_seed'], c['eval_seeds']
        assert str(seed) not in thresholds
        checkpoint = normal / 'checkpoints' / '2000.pt'
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        model = Ensemble().eval().requires_grad_(False)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        cal = read_b(calibration_dir, seed, 1., digest, calibration=True)
        forecast(model, cal)  # 校准归属核验，阈值仍使用当步日志。
        limits = {b: calibrate(cal, seed, b, calibration) for b in (True, False)}
        thresholds[str(seed)] = limits[True]
        for gain, folder in scenarios.items():
            assert manifest(folder)['config']['eval_seeds'] == resets
            runs = read_b(folder, seed, gain, digest)
            raw = forecast(model, runs)
            for bounded, q in limits.items():
                data = replay(raw, runs, gain, q, bounded)
                data['reset_seed'] = np.repeat(resets, c['steps'])
                key = dict(train_seed=seed, gain=gain, bounded=bounded)
                summarize(data, key, events, warnings, posture)
                steps.extend(dict(**key, **dict(zip(data, values))) for values in zip(*data.values()))
                if bounded:
                    traces[seed, gain] = data
                    group = f'{gain:g}'.replace('.', '')
                    forecasts[f'{seed}/b_{group}'] = shadow(data, gain)
    for name, obj in [('thresholds', thresholds), ('shadow', forecasts)]:
        with (root / f'{name}.json').open('x', encoding='utf8') as f:
            json.dump(obj, f, indent=2, allow_nan=False)
    for name, rows in [('calibration', calibration), ('steps', steps), ('events', events),
                       ('warnings', warnings), ('posture', posture)]:
        write_table(root / f'{name}.csv', rows)
    scatter(root, traces, thresholds)
