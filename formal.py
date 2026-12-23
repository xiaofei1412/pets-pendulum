"""v1.0 入口。开发回归、只含键的清单、单模型实跑、只读汇总严格分开。"""

import csv
import hashlib
import json
import subprocess
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import experiment as ex
from adapt import GRID, MIN_RMS, PENALTY, WINDOW
from report import write_table


MODES = ('preflight', 'matrix', 'm3', 'm3-report', 'm4-check', 'm4', 'm4-report',
         'm5-check', 'm5', 'm5-report')
PROTOCOL = 'd8185091fd90d0475d87cdfd06e20542435434eafecd071b1701c1816f61c36c'
TRAINS = (101, 102, 103, 104, 105)
CALIBRATION = tuple(range(2100, 2110))
EVAL = tuple(range(3100, 3108))
KEY = ('phase', 'train_seed', 'checkpoint_step', 'planner_seed', 'gain', 'method', 'reset_seed')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def rows(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def equivalent(method, gain):
    # 仅用于清单中的复用指向，不生成新的等价回合。
    if method == 'F' and gain == .8:
        return 'A'
    if method == 'K' and gain == 1.:
        return 'B'
    return method


def settings(train, evaluation, calibration, device):
    c = ex.settings(train)
    c.update(formal_entry=True, planner_seed=train, eval_seeds=list(evaluation),
             early_seeds=list(evaluation[:4]), calibration_seeds=list(calibration),
             render_seed=evaluation[0] if train == TRAINS[0] else None,
             cuda_graph=device == 'cuda', gains=[1., .8, .6], window=WINDOW,
             min_command_rms=MIN_RMS, penalty=PENALTY, grid=GRID.tolist(),
             quantile='linear', q=.95, q_low=.5, strict_alarm=True, member_omega_clip=8.,
             saturation=1.99, hold_steps=20, angle_deg=15., omega=1.)
    return c


def stream_map(c, planner):
    seeds = ex.seed_map(c)
    if planner != c['train_seed']:
        # 只替换评估初态的 CEM、分派、噪声，不能替换训练和随机对照。
        other = ex.seed_map(dict(c, train_seed=planner))['cem_assignment_noise']
        for reset in c['eval_seeds']:
            seeds['cem_assignment_noise'][str(reset)] = other[str(reset)]
    return seeds


def keys(c, seeds, second):
    s, last = c['train_seed'], c['checkpoints'][-1]
    m3, later, reuse = [], [], []

    def key(phase, step, gain, method, reset, planner=s):
        return dict(zip(KEY, (phase, s, step, planner, gain, method, reset)))

    for i, reset in enumerate(seeds['train']):
        m3.append(key('train', i*c['steps'], 1., 'B' if i else 'U', reset))
    for k in c['checkpoints'][:-1]:
        m3.extend(key('early', k, 1., 'B', r) for r in c['early_seeds'])
    m3.extend(key('calibration', last, 1., 'B', r) for r in c['calibration_seeds'])
    m3.extend(key('eval', 0, 1., 'U', r) for r in c['eval_seeds'])
    for gain in c['gains']:
        for reset in c['eval_seeds']:
            m3.append(key('eval', last, gain, 'B', reset))
            for method in ('A', 'D', 'R', 'K', 'F'):
                if method == 'F' and gain != .8:
                    continue
                row = key('eval', last, gain, method, reset)
                source = equivalent(method, gain)
                if source == method:
                    later.append(row)
                else:
                    reuse.append(dict(row, source_method=source))
            if gain == .8:
                later.extend(key('eval', last, gain, m, reset, second) for m in ('B', 'R'))
    return m3, later, reuse


def identity(row):
    return tuple(str(row[k]) for k in KEY)


def matrix(trains, evaluation, calibration, device):
    """只生成元数据，不初始化环境、网络或优化器。"""
    assert len(set(trains)) == len(trains) and len(trains) > 1
    configs, streams, second_streams = {}, {}, {}
    jobs, later, aliases = [], [], []
    used = set(evaluation) | set(calibration)
    assert len(used) == len(evaluation) + len(calibration)
    for s, second in zip(trains, trains[1:] + trains[:1]):
        c = settings(s, evaluation, calibration, device)
        seeds = stream_map(c, s)
        assert not used.intersection(seeds['train'])
        used.update(seeds['train'])
        configs[str(s)], streams[str(s)] = c, seeds
        other = stream_map(c, second)['cem_assignment_noise']
        second_streams[str(s)] = dict(planner_seed=second, cem_assignment_noise={
            str(r): other[str(r)] for r in evaluation})
        now, future, reuse = keys(c, seeds, second)
        jobs.extend(now)
        later.extend(future)
        aliases.extend(reuse)
    actual = {identity(r) for r in jobs + later}
    assert len(actual) == len(jobs) + len(later)
    for row in aliases:
        assert identity(row) not in actual
        assert identity(dict(row, method=row['source_method'])) in actual
    return dict(configs=configs, streams=streams, second_streams=second_streams), jobs, later, aliases


def validate_records(folder, planned):
    actual = rows(folder/'episodes.csv')
    assert len(actual) == len(planned) == len(set(map(identity, planned)))
    assert set(map(identity, actual)) == set(map(identity, planned))
    paths = {r['trajectory'] for r in actual}
    assert len(paths) == len(planned)
    assert all(r['status'] == 'completed' and int(r['steps']) == 200
               and r['run_id'] == folder.name and (folder/r['trajectory']).is_file() for r in actual)


def preflight(root, m, inputs):
    from diagnosis import calibrate, read_b
    from control_report import check_trace

    normal, other, weak, cal11, cal12, diag, adaptive, swapped = inputs
    c = m['config']
    assert [read_json(p/'manifest.json')['config']['train_seed']
            for p in (normal, other, weak, cal11, cal12, adaptive, swapped)] == [11,12,11,11,12,11,11]
    assert read_json(other/'manifest.json')['config'] == ex.settings(12)
    ex.check(root, m)
    ref = read_json(diag/'thresholds.json')
    for seed, baseline, folder in [(11, normal, cal11), (12, other, cal12)]:
        sha = digest(baseline/'checkpoints/2000.pt')
        assert calibrate(read_b(folder, seed, 1., sha, True), seed, True, []) == ref[str(seed)]
    m.update(calibration_match=[11, 12], checks=[])
    c.update(threshold_R=ref['11']['R'], threshold_D=ref['11']['D'])
    # 重训一次开发模型，验证训练阶段也与原实现逐步一致，绝不进入正式样本。
    ex.train(root, m)
    for step in c['checkpoints']:
        name = f'checkpoints/{step}.pt'
        a, b = (torch.load(p/name, map_location='cpu', weights_only=True) for p in (normal, root))
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    m['matched_checkpoints'] = c['checkpoints']
    model = ex.load_frozen(root/'checkpoints/2000.pt', c, m['device'])

    def compare(folder, phase, seed, method, gain, data):
        r, = [r for r in rows(folder/'episodes.csv') if r['phase'] == phase and r['method'] == method
              and int(r['reset_seed']) == seed and float(r.get('gain', 1)) == gain]
        path = r.get('trajectory', f'{phase}/{method}_{seed}.npz')
        with np.load(folder/path) as old:
            fields = ex.compare_records(old, data, c['steps'])
        m['checks'].append(dict(reference=f'{folder.name}/{path}', fields=fields, equal_steps=c['steps']))

    for r in rows(root/'episodes.csv'):
        with np.load(root/r['trajectory']) as z:
            compare(normal, 'train', int(r['reset_seed']), r['method'], 1., z)
    for reset in (1104, 1105):
        for g in (1., .8):
            for method in ('B', 'A', 'R'):
                src = (normal if g == 1. else weak) if method == 'B' else adaptive
                z = ex.episode(root, m, model, 'eval', reset, method, 2000, g)
                compare(src, 'eval', reset, method, g, z)
    d = ex.episode(root, m, model, 'eval', 1104, 'D', 2000, .6)
    check_trace(d, rows(root/'episodes.csv')[-1], .6, 'D', c)
    # 核对第二流时只重建规划随机数，并保留主流映射。
    second = stream_map(c, 12)
    m['second_stream'] = second['cem_assignment_noise']
    trial = dict(m, seeds=second, config=dict(c, planner_seed=12))
    z = ex.episode(root, trial, model, 'eval', 1104, 'B', 2000, .8)
    m['completed_episodes'] = trial['completed_episodes']
    compare(swapped, 'eval', 1104, 'B', .8, z)
    assert m['completed_episodes'] == 24 and len(m['checks']) == 23


def run_seed(root, m, planned):
    c, device = m['config'], m['device']
    step = ex.train(root, m)
    assert step == c['checkpoints'][-1]
    m['checkpoints_sha256'] = {str(k): digest(root/f'checkpoints/{k}.pt') for k in c['checkpoints']}
    m['model_sha256'] = m['checkpoints_sha256'][str(c['checkpoints'][-1])]
    for phase in ('early', 'calibration'):
        (root/phase).mkdir()
    current = None
    for row in planned:
        phase, step = row['phase'], row['checkpoint_step']
        if phase == 'train':
            continue
        # 所有评估在训练全部结束后单独加载；U 的预测只记录，不能影响随机命令。
        k = step or c['checkpoints'][-1]
        if k != current:
            model = ex.load_frozen(root/f'checkpoints/{k}.pt', c, device)
            current = k
        ex.episode(root, m, model, phase, row['reset_seed'], row['method'], step, row['gain'])
    validate_records(root, planned)


def verified(folder, phase, m):
    src = read_json(folder/'manifest.json')
    assert src['status'] == 'completed' and src['phase'] == phase
    assert src['protocol'] == 'v1.0' and src['protocol_sha256'] == digest(folder/'protocol.md') == PROTOCOL
    assert src['source_sha256'] == m['source_sha256']
    for name, sha in src['source_sha256'].items():
        assert sha == digest(folder/'source'/name)
    return src


def run_locked(root, m, inputs, train_seed):
    phase = m['phase']
    if phase == 'preflight':
        preflight(root, m, inputs)
        return
    if phase == 'matrix':
        tests = verified(inputs[0], 'preflight', m)
        assert tests['tests_passed'] and tests['matched_checkpoints'] == ex.settings()['checkpoints']
        assert tests['device'] == m['device']
        plan, jobs, later, aliases = matrix(TRAINS, EVAL, CALIBRATION, m['device'])
        assert (len(jobs), len(later), len(aliases)) == (320, 520, 80)
        for name, records in [('keys', jobs), ('reserved_keys', later), ('reuse', aliases)]:
            write_table(root/f'{name}.csv', records)
        ex.save(root/'settings.json', plan)
        m.update(config=dict(m3_steps=64000, reserved_steps=104000, f_probability=1.0),
                 seeds=dict(train=TRAINS, eval=EVAL, calibration=CALIBRATION),
                 locks={name: digest(root/name) for name in ('keys.csv','reserved_keys.csv','reuse.csv','settings.json')})
        return
    lock = inputs[0]
    spec = verified(lock, 'matrix', m)
    for name, sha in spec['locks'].items():
        assert digest(lock/name) == sha
    plan, jobs, _, _ = matrix(TRAINS, EVAL, CALIBRATION, spec['device'])
    assert plan == read_json(lock/'settings.json')
    assert list(map(identity, jobs)) == list(map(identity, rows(lock/'keys.csv')))
    m.update(locks=spec['locks'], matrix=lock.name)
    if phase == 'm3':
        seed = str(train_seed)
        assert m['device'] == spec['device'] and train_seed in TRAINS
        m.update(config=plan['configs'][seed], seeds=plan['streams'][seed])
        subset = [row for row in jobs if row['train_seed'] == train_seed]
        write_table(root/'keys.csv', subset)
        ex.save(root/'manifest.json', m)
        run_seed(root, m, subset)
        return

    from diagnosis import formal_diagnose
    from m3_report import report
    m.update(seeds=spec['seeds'], config=spec['config'], new_env_steps=0)
    for s, folder in zip(TRAINS, inputs[1:], strict=True):
        src = verified(folder, 'm3', m)
        assert src['locks'] == spec['locks'] and src['matrix'] == lock.name
        assert src['config'] == plan['configs'][str(s)] and src['seeds'] == plan['streams'][str(s)]
        for step, sha in src['checkpoints_sha256'].items():
            assert digest(folder/f'checkpoints/{step}.pt') == sha
        validate_records(folder, [r for r in jobs if r['train_seed'] == s])
    report(root, inputs[1:])
    formal_diagnose(root, inputs[1:])
    m.update(input_episodes=len(jobs), thresholds_sha256=digest(root/'thresholds.json'))


def execute(args):
    if not __debug__:
        raise RuntimeError('Protocol checks require assertions')
    if digest(Path('../internal/PLAN.md')) != PROTOCOL:
        raise ValueError('Protocol digest mismatch')
    phase, root, inputs = args.mode, args.root, args.inputs or []
    counts = {'preflight':8, 'matrix':1, 'm3':1, 'm3-report':1+len(TRAINS),
              'm4-check':2, 'm4':1, 'm4-report':1+len(TRAINS),
              'm5-check':3, 'm5':1, 'm5-report':1+len(TRAINS)}
    if len(inputs) != counts[phase]:
        raise ValueError('Check ordered input directories')
    if args.train_seed not in (TRAINS if phase in ('m3', 'm4', 'm5') else (None,)):
        raise ValueError('Only m3, m4 and m5 accept a locked training seed')
    device = 'cpu' if phase.endswith('-report') else args.device
    c = settings(11, range(1100, 1108), range(1200, 1210), device) if phase == 'preflight' else {}
    torch.set_num_threads(ex.settings()['threads'])
    torch.use_deterministic_algorithms(True)
    root.mkdir(parents=True)
    start = perf_counter()
    m = ex.snapshot(root, phase, device, c)
    m.update(inputs=[p.name for p in inputs], code_ref=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip())
    path = root/'manifest.json'
    ex.save(path, m)
    try:
        assert digest(root/'protocol.md') == m['protocol_sha256'] == PROTOCOL
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        if phase.startswith('m5'):
            from m5 import run
            run(root, m, inputs, args.train_seed, args.baseline)
        elif phase.startswith('m4'):
            from m4 import run
            run(root, m, inputs, args.train_seed, args.baseline)
        else:
            run_locked(root, m, inputs, args.train_seed)
        m['status'] = 'completed'
    except BaseException:
        m.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        if device == 'cuda':
            m.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                     peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        m.update(finished_at=ex.timestamp(), wall_s=perf_counter()-start)
        ex.save(path, m)
