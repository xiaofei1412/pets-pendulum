"""M4 只消费已冻结的 M3 结果。沿用原 episode，新增版本边界、配对和回放检查。"""

import contextlib
import hashlib
import json
import unittest

import numpy as np

import experiment as ex
from control_report import check_trace
from formal import (CALIBRATION, EVAL, TRAINS, digest, matrix, read_json,
                    rows, stream_map, validate_records, verified)
from report import write_table


M3_CODE = '72194858ca7ea3d7c330cd38fc501291601d830d'
M3_SOURCE = '0df00a061d85c79692f0f2c1cfb87e714f4a6bd2b1622d22f3b6fdc147e7fd85'
THRESHOLDS = '896be29c26078e6798126b5f5dc3f26e3db818f26193d6af85e55d8bc788436c'
MIN_TESTS = 29


def inputs_from_m3(lock, report, m):
    # 先固定旧版 16 个文件的完整哈希表，再按旧版 verified 核验各批次。
    old = read_json(report/'manifest.json')
    hashes = old['source_sha256']
    assert hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() == M3_SOURCE
    assert old['code_ref'] == M3_CODE and old['inputs'][0] == lock.name
    verified(report, 'm3-report', old)
    spec = verified(lock, 'matrix', old)
    assert spec['code_ref'] == M3_CODE and spec['locks'] == old['locks']
    for name, sha in spec['locks'].items():
        assert digest(lock/name) == sha
    for name in ('experiment.py', 'model.py', 'planner.py', 'adapt.py', 'requirements.txt'):
        assert hashes[name] == m['source_sha256'][name]
    assert digest(report/'thresholds.json') == old['thresholds_sha256'] == THRESHOLDS
    if m['phase'] != 'm4-report':
        assert m['device'] == spec['device']
    plan, jobs, pending, aliases = matrix(TRAINS, EVAL, CALIBRATION, spec['device'])
    assert plan == read_json(lock/'settings.json')
    for name, tasks in [('keys', jobs), ('reserved_keys', pending), ('reuse', aliases)]:
        assert rows(lock/f'{name}.csv') == [{k:str(v) for k,v in r.items()} for r in tasks]
    assert (len(jobs), len(pending), len(aliases)) == (320, 520, 80)
    audit = read_json(report/'audit.json')
    assert audit['status'] == 'passed' and audit['code_ref'] == M3_CODE
    folders = [report.parent/name for name in old['inputs'][1:]]
    for seed, f in zip(TRAINS, folders, strict=True):
        src = verified(f, 'm3', old)
        s = str(seed)
        assert src['code_ref'] == M3_CODE and src['matrix'] == lock.name and src['locks'] == spec['locks']
        assert src['config'] == plan['configs'][s] and src['seeds'] == plan['streams'][s]
        assert src['checkpoints_sha256'] == audit['weights'][s]
        assert src['model_sha256'] == digest(f/'checkpoints/2000.pt') == audit['weights'][s]['2000']
        validate_records(f, [r for r in jobs if r['train_seed'] == seed])
        for r in rows(f/'episodes.csv'):
            path = r['trajectory']
            assert digest(f/path) == audit['trajectories_sha256'][f'{f.name}/{path}']
    m.update(locks=spec['locks'], thresholds_sha256=THRESHOLDS, matrix=lock.name,
             m3_code_ref=M3_CODE, m3_report=report.name, m3_manifest_sha256=digest(report/'manifest.json'),
             m3_audit_sha256=digest(report/'audit.json'))
    return plan, folders, pending, read_json(report/'thresholds.json')


def gate(root, m, dev):
    # 用开发集的真实知情轨迹核对计费及 t=0 动作。没有训练、校准或正式环境交互。
    ref = read_json(dev/'manifest.json')
    assert ref['phase'] == 'shift' and ref['status'] == 'completed'
    assert ref['config']['train_seed'] == 11
    checks = []
    for r in rows(dev/'episodes.csv'):
        if r['method'] == 'K':
            with np.load(dev/r['trajectory']) as z:
                check_trace(dict(z), r, .8, 'K', ref['config'])
            checks.append(int(r['reset_seed']))
    assert sorted(checks) == list(range(1100, 1108))
    m.update(dev_reference=dev.name, known_gain_checks=checks)
    with (root/'tests.log').open('x', encoding='utf8') as log, contextlib.redirect_stdout(log):
        suite = unittest.defaultTestLoader.discover('.')
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun < MIN_TESTS:
        raise RuntimeError('Check tests.log before collecting M4')
    m.update(tests_passed=result.testsRun, config=dict(episodes=520, new_steps=104000,
             reused_baselines=120, aliases=80), new_env_steps=0)
    print(f'{result.testsRun} tests passed, {len(checks)} K episodes verified')


def compare_prefix(b, z):
    # 首次使用非 1 增益之前，规划输入和随机流都相同，包含低激励或未触发的窗口。
    changed = np.flatnonzero(z['model_gain'] != 1.)
    end = int(changed[0]) if len(changed) else 200
    assert end >= 10
    for field in ('obs', 'u', 'next_obs', 'reward_cmd', 'delta_mean', 'delta_var'):
        np.testing.assert_array_equal(b[field][:end], z[field][:end], err_msg=field)
    return end


def collect(root, m, parent, tasks):
    c, seeds = m['config'], m['seeds']
    second = m['second_stream']['planner_seed']
    other = stream_map(c, second)
    assert {k:other['cem_assignment_noise'][k] for k in map(str, EVAL)} == m['second_stream']['cem_assignment_noise']
    model = ex.load_frozen(parent/'checkpoints/2000.pt', c, m['device'])
    (root/'eval').mkdir()
    (root/'frames').mkdir()
    write_table(root/'keys.csv', tasks)
    ex.save(root/'manifest.json', m)
    base = {}
    for r in rows(parent/'episodes.csv'):
        if r['phase'] == 'eval' and r['method'] == 'B':
            with np.load(parent/r['trajectory']) as z:
                base[c['train_seed'], float(r['gain']), int(r['reset_seed'])] = dict(z)
    prefixes = []
    for job in tasks:
        p, g, reset, method = (job[k] for k in ('planner_seed', 'gain', 'reset_seed', 'method'))
        assert p in (c['train_seed'], second)
        # 每回合独立重建控制器。共用原模型，换流只换评估初态对应的三组规划随机数。
        m['config'] = dict(c, planner_seed=p)
        m['seeds'] = other if p == second else seeds
        try:
            z = ex.episode(root, m, model, 'eval', reset, method, 2000, g)
        finally:
            m['config'], m['seeds'] = c, seeds
        np.testing.assert_array_equal(z['obs'][0], base[c['train_seed'], g, reset]['obs'][0])
        if method == 'B':
            assert p == second and g == .8
            base[p,g,reset] = z
        elif method == 'K':
            np.testing.assert_array_equal(z['model_gain'], g)
        else:
            prefixes.append(dict(**job, matched_steps=compare_prefix(base[p,g,reset], z)))
    validate_records(root, tasks)
    assert len(prefixes) == 80 and len(base) == 32
    write_table(root/'prefixes.csv', prefixes)
    m.update(new_env_steps=len(tasks)*200, trajectories_sha256=trajectory_hashes(root))


def trajectory_hashes(folder):
    return {r['trajectory']:digest(folder/r['trajectory']) for r in rows(folder/'episodes.csv')}


def run(root, m, inputs, train_seed, dev):
    phase = m['phase']
    if phase == 'm4-check':
        if dev is None:
            raise ValueError('Provide the development shift baseline via --baseline')
        inputs_from_m3(*inputs, m)
        gate(root, m, dev)
        return

    check = inputs[0]
    passed = verified(check, 'm4-check', m)
    assert passed['code_ref'] == m['code_ref'] and passed['tests_passed'] >= MIN_TESTS
    lock, report = (check.parent/name for name in passed['inputs'])
    plan, parents, pending, thresholds = inputs_from_m3(lock, report, m)
    for k in ('locks', 'thresholds_sha256', 'm3_manifest_sha256', 'm3_audit_sha256'):
        assert m[k] == passed[k]
    m.update(gate=check.name, gate_sha256=digest(check/'manifest.json'))
    for i, seed in enumerate(TRAINS):
        if phase == 'm4' and train_seed != seed:
            continue
        s, parent = str(seed), parents[i]
        jobs = [r for r in pending if r['train_seed'] == seed]
        c = dict(plan['configs'][s], threshold_R=thresholds[s]['R'], threshold_D=thresholds[s]['D'])
        expected = dict(config=c, seeds=plan['streams'][s], second_stream=plan['second_streams'][s],
                        parent=parent.name, model_sha256=digest(parent/'checkpoints/2000.pt'))
        if phase == 'm4':
            m.update(expected)
            collect(root, m, parent, jobs)
            return
        folder = inputs[i+1]
        batch = verified(folder, 'm4', m)
        assert batch['gate_sha256'] == m['gate_sha256'] and batch['code_ref'] == m['code_ref']
        assert all(batch[k] == v for k,v in expected.items())
        validate_records(folder, jobs)
        assert batch['trajectories_sha256'] == trajectory_hashes(folder)
    from m4_report import report as summarize
    from m4_plots import plot
    m.update(config=passed['config'], seeds=read_json(lock/'manifest.json')['seeds'],
             new_env_steps=0, input_episodes=len(pending)+120)
    summarize(root, parents, inputs[1:], rows(lock/'reuse.csv'))
    plot(root)
