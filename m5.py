"""M5-E1 时间结构探索。先验收并封存序列，再按键执行，最后离线回放。"""

import contextlib
import hashlib
import json
import shutil
import unittest
from pathlib import Path

import numpy as np

import experiment as ex
from formal import PROTOCOL, TRAINS, digest, read_json, rows, verified
from m4 import THRESHOLDS, inputs_from_m3
from report import write_table


PLAN = 'ea9d5ebc2f6e6bace408f4699084a88e87b7131b6046fa7c77f6046d58918175'
M4_CODE = 'c37103ef966b2df658f63efa5bc5c9c271689f13'
M4_SOURCE = 'bc7043a94c65ac4444adf6ccb1354388f5588019011709749a4e1ec1c58e8555'
RESETS = tuple(range(4100, 4108))
METHODS = ('B', 'M', 'A', 'R')
MIN_TESTS = 37


def schedule(seed, reset):
    """每个开局对应一条 200 位字符串。独立的扰动 RNG 只在锁定清单时使用。"""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([5001, seed, reset])))
    block = np.repeat([1, 0, 1, 0], 50)
    mix = np.r_[1, rng.permutation(np.repeat([1, 0], [99, 100]))]
    for order, bits in (('block', block), ('mix', mix)):
        for start, seq in (('normal', bits), ('weak', 1-bits)):
            text = ''.join(map(str, seq))
            yield dict(train_seed=seed, reset_seed=reset, order=order, start=start, bits=text,
                       schedule_sha256=hashlib.sha256(text.encode('ascii')).hexdigest())


def original(inputs, m):
    matrix, old, control = inputs
    ref = read_json(control/'manifest.json')
    source = json.dumps(ref['source_sha256'], sort_keys=True).encode()
    assert hashlib.sha256(source).hexdigest() == M4_SOURCE and ref['code_ref'] == M4_CODE
    verified(control, 'm4-report', ref)
    # 使用 M4 归档的版本校验 M3，M5 只新增时变执行、计时与记录。
    check = dict(ref)
    plan, parents, _, limits = inputs_from_m3(matrix, old, check)
    for k in ('locks', 'thresholds_sha256', 'm3_audit_sha256', 'm3_manifest_sha256'):
        assert check[k] == ref[k]
    for name in ('planner.py', 'model.py', 'requirements.txt'):
        assert m['source_sha256'][name] == ref['source_sha256'][name]
    m.update(thresholds_sha256=THRESHOLDS, m4_code_ref=M4_CODE, m3_code_ref=ref['m3_code_ref'],
             origin={p.name:digest(p/'manifest.json') for p in inputs})
    if m['phase'] != 'm5-report':
        assert m['device'] == read_json(matrix/'manifest.json')['device']
    return plan, parents, limits


def regression(root, m, dev):
    with (root/'tests.log').open('x', encoding='utf8') as log, contextlib.redirect_stdout(log):
        suite = unittest.defaultTestLoader.discover('.')
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun < MIN_TESTS:
        raise RuntimeError('Check tests.log before generating schedules')
    ref = read_json(dev/'manifest.json')
    assert ref['phase'] == 'preflight' and ref['status'] == 'completed'
    assert ref['config']['train_seed'] == 11 and ref['device'] == m['device']
    c = ref['config']
    trial = dict(m, config=c, seeds=ref['seeds'])
    model = ex.load_frozen(dev/'checkpoints/2000.pt', c, m['device'])
    (root/'eval').mkdir()
    # 仅开发恒定正常场景。用存档轨迹逐字段比对时变入口，计时除外。
    fixed = dict(order='constant', start='normal', bits='1'*200,
                 schedule_sha256=hashlib.sha256(b'1'*200).hexdigest())
    checks = {}
    for r in rows(dev/'episodes.csv'):
        if r['reset_seed']=='1104' and r['gain']=='1.0' and r['method'] in ('B','A','R'):
            z = ex.episode(root, trial, model, 'eval', 1104, r['method'], 2000, schedule=fixed)
            with np.load(dev/r['trajectory']) as old:
                checks[r['method']] = ex.compare_records(old, z, 200)
    assert set(checks)=={'B','A','R'} and trial['completed_episodes']==3
    m.update(tests_passed=result.testsRun, dev_reference=dev.name, checks=checks, completed_episodes=3,
             development_steps=600, new_env_steps=0, dev_config=c, dev_seeds=ref['seeds'])


def freeze(root, m, plan, limits):
    # 清单创建前，对旧索引中的所有初态查重，包括各模型的训练初态。
    used = {int(r['reset_seed']) for p in root.parent.glob('*/episodes.csv')
            for r in rows(p) if r.get('reset_seed')}
    assert not used.intersection(RESETS)
    configs, streams, schedules, jobs = {}, {}, [], []
    for s in TRAINS:
        k = str(s)
        c = dict(plan['configs'][k], eval_seeds=list(RESETS), calibration_seeds=[], early_seeds=[],
                 render_seed=None, threshold_R=limits[k]['R'], gains=[1.,.6], fixed_mean=.8,
                 eval_episodes=128, methods=list(METHODS))
        configs[k] = c
        streams[k] = ex.seed_map(c)
        for reset in RESETS:
            for seq in schedule(s, reset):
                schedules.append(seq)
                for method in METHODS:
                    jobs.append(dict(phase='eval', train_seed=s, checkpoint_step=2000, planner_seed=s,
                                     reset_seed=reset, order=seq['order'], start=seq['start'], method=method,
                                     schedule_sha256=seq['schedule_sha256']))
    assert len(jobs) == len({key(r) for r in jobs}) == 640 and len(schedules) == 160
    write_table(root/'keys.csv', jobs)
    write_table(root/'schedules.csv', schedules)
    ex.save(root/'settings.json', dict(configs=configs, streams=streams))
    m.update(locks={name:digest(root/name) for name in ('keys.csv','schedules.csv','settings.json')},
             config=dict(episodes=640, steps=128000, prior_resets=len(used), overlap=0,
                         generator='PCG64 SeedSequence([5001, train_seed, reset_seed])'),
             seeds=dict(train=TRAINS, eval=RESETS))


def key(r):
    return (int(r['train_seed']), int(r['reset_seed']), r['order'], r['start'], r['method'])


def check_batch(folder, jobs):
    actual = rows(folder/'episodes.csv')
    assert len(jobs)==len(actual)==len({r['trajectory'] for r in actual})==128
    for r, job in zip(actual, jobs):
        assert r['status']=='completed' and r['steps']=='200' and r['run_id']==folder.name
        assert all(r[k]==v for k,v in job.items())
    return {r['trajectory']:digest(folder/r['trajectory']) for r in actual}


def collect(root, m, parent, jobs, sequences):
    (root/'eval').mkdir()
    write_table(root/'keys.csv', jobs)
    ex.save(root/'manifest.json', m)
    model = ex.load_frozen(parent/'checkpoints/2000.pt', m['config'], m['device'])
    prefixes = []
    for job in jobs:
        s, reset, order, start, method = key(job)
        seq = sequences[s,reset,order,start]
        assert seq['schedule_sha256'] == job['schedule_sha256']
        z = ex.episode(root, m, model, 'eval', reset, method, 2000, schedule=seq)
        if method=='B':
            base = z
        else:
            # 直到首次改变规划增益，两者的可见历史和随机流均应一致。
            changed = np.flatnonzero(z['model_gain']!=1.)
            n = int(changed[0]) if len(changed) else 200
            assert n>=10
            for name in ('obs','u','next_obs','reward_cmd','delta_mean'):
                np.testing.assert_array_equal(base[name][:n],z[name][:n])
            prefixes.append(dict(**job, matched_steps=n))
    write_table(root/'prefixes.csv', prefixes)
    m.update(new_env_steps=25600, trajectories_sha256=check_batch(root, jobs))


def run(root, m, inputs, seed, dev):
    path = Path('../internal/M5_PLAN.md')
    assert digest(path)==PLAN
    (root/'protocol.md').rename(root/'formal_protocol.md')
    shutil.copyfile(path, root/'protocol.md')
    assert digest(root/'protocol.md') == PLAN and digest(root/'formal_protocol.md')==PROTOCOL
    m.update(protocol='M5-E1', protocol_sha256=PLAN, formal_protocol_sha256=PROTOCOL)
    if m['phase']=='m5-check':
        plan, _, limits = original(inputs, m)
        regression(root, m, dev)
        freeze(root, m, plan, limits)
        return

    gate = inputs[0]
    lock = read_json(gate/'manifest.json')
    assert lock['status']=='completed' and lock['phase']=='m5-check' and lock['tests_passed']>=MIN_TESTS
    assert lock['protocol']=='M5-E1' and lock['protocol_sha256']==digest(gate/'protocol.md')==PLAN
    assert lock['formal_protocol_sha256']==digest(gate/'formal_protocol.md')==PROTOCOL
    assert m['source_sha256']==lock['source_sha256'] and m['code_ref']==lock['code_ref']
    for name,h in lock['source_sha256'].items():
        assert digest(gate/'source'/name)==h
    for name,h in lock['locks'].items():
        assert digest(gate/name)==h
    _, parents, limits = original([gate.parent/n for n in lock['inputs']],m)
    assert m['origin']==lock['origin']
    m.update(locks=lock['locks'], gate=gate.name, gate_sha256=digest(gate/'manifest.json'))
    settings, keys = read_json(gate/'settings.json'), rows(gate/'keys.csv')
    sequences = {(int(r['train_seed']),int(r['reset_seed']),r['order'],r['start']):r
                 for r in rows(gate/'schedules.csv')}
    models, traces = {}, {}
    for i,s in enumerate(TRAINS):
        if seed is not None and seed!=s:
            continue
        parent = parents[i]
        tasks = [r for r in keys if int(r['train_seed'])==s]
        selected = dict(config=settings['configs'][str(s)], seeds=settings['streams'][str(s)],
                        parent=parent.name, model_sha256=digest(parent/'checkpoints/2000.pt'))
        if seed is not None:
            m.update(selected)
            collect(root, m, parent, tasks, sequences)
            return
        folder = inputs[i+1]
        batch = read_json(folder/'manifest.json')
        assert batch['status']=='completed' and batch['phase']=='m5'
        for field in ('source_sha256','gate_sha256','code_ref','locks','protocol_sha256','thresholds_sha256'):
            assert batch[field]==m[field]
        assert all(batch[k]==v for k,v in selected.items())
        assert check_batch(folder,tasks)==batch['trajectories_sha256']
        models[s] = ex.load_frozen(parent/'checkpoints/2000.pt', selected['config'], 'cpu')
        for r in rows(folder/'episodes.csv'):
            with np.load(folder/r['trajectory']) as z:
                traces[key(r)] = dict(z, trajectory=folder.name+'/'+r['trajectory'])
    from m5_report import report
    from m5_mechanism import diagnose
    from m5_plots import plot
    assert len(traces)==640
    m.update(config=lock['config'], seeds=lock['seeds'], input_episodes=len(traces), new_env_steps=0)
    report(root, traces)
    diagnose(root, traces, models, limits)
    plot(root, traces)
