"""Pendulum-v1 development and formal runs. Execute from the repository directory."""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import traceback
import unittest
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')

import gymnasium as gym
import numpy as np
import torch

from adapt import GRID, MIN_RMS, PENALTY, WINDOW, Monitor, rms, signals
from model import Ensemble, targets
from planner import Config, ExpectedMPC, GraphMPC, MPC, reward


class Actuator(gym.ActionWrapper):
    def __init__(self, env, gain=1.0):
        super().__init__(env)
        self.gain = gain

    def action(self, action):
        return np.clip(self.gain * action, -2, 2)


def settings(train_seed=11):
    return dict(env='Pendulum-v1', gain=1., train_seed=train_seed, steps=200, episodes=10,
                checkpoints=[200, 600, 1000, 2000], eval_seeds=list(range(1100, 1108)),
                render_seed=1100, width=128, epochs=10, batch_size=64, lr=1e-3,
                weight_decay=[1e-4, 2.5e-4, 2.5e-4, 5e-4], planner=asdict(Config()),
                bootstrap='per update', propagation='balanced TS1', threads=8)


def seed_map(c):
    def derive(stream, index=0):
        return int(np.random.SeedSequence([c['train_seed'], stream, index]).generate_state(1)[0])

    train = [derive(0, i) for i in range(c['episodes'])]
    resets = train + c['eval_seeds'] + c.get('calibration_seeds', [])
    assert len(set(resets)) == len(resets)
    assert not set(train).intersection([*range(1100, 1108), *range(1200, 1210),
                                       *range(2100, 2110), *range(3100, 3108)])
    return dict(train=train, init=derive(1), bootstrap=derive(2),
                random={str(s): derive(3, s) for s in resets},
                cem_assignment_noise={str(s): [derive(i, s) for i in (4, 5, 6)] for s in resets})


def timestamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')


def snapshot(root, mode, device, c):
    code = root / 'source'
    code.mkdir()
    for path in [*Path('.').glob('*.py'), Path('requirements.txt')]:
        shutil.copyfile(path, code / path.name)
    plan = Path('../internal/PLAN.md')
    if plan.is_file():
        shutil.copyfile(plan, root / 'protocol.md')
    cuda = torch.cuda.is_available()
    return dict(run_id=root.name, started_at=timestamp(), phase=mode, status='running',
                command='python ' + ' '.join(sys.argv), protocol='v1.0',
                protocol_sha256=hashlib.sha256(plan.read_bytes()).hexdigest() if plan.exists() else None,
                source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in code.iterdir()},
                config=c, seeds=seed_map(c) if c else {}, python=sys.version, os=platform.platform(),
                cpu=platform.processor(), device=device, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if cuda else None,
                gpu_mib=torch.cuda.get_device_properties(0).total_memory / 2**20 if cuda else None,
                driver=subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                                 '--format=csv,noheader'], text=True).strip() if cuda else None,
                packages={p: version(p) for p in ('torch', 'gymnasium', 'pygame-ce', 'numpy', 'matplotlib')},
                completed_episodes=0)


def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def latency(ms):
    return dict(n=len(ms), mean_ms=float(np.mean(ms)), p50_ms=float(np.median(ms)),
                p95_ms=float(np.percentile(ms, 95)), decisions_per_second=1000 / float(np.mean(ms)))


def check(root, manifest):
    with (root / 'tests.log').open('w', encoding='utf8') as log:
        import contextlib
        with contextlib.redirect_stdout(log):
            suite = unittest.defaultTestLoader.loadTestsFromNames(
                ['test_pets.TestIntervention'] if manifest['phase'] == 'equivalence'
                else ['test_pets', 'test_adapt', 'test_diagnosis', 'test_m3_report', 'test_formal'])
            result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    print((root / 'tests.log').read_text(encoding='utf8'))
    if not result.wasSuccessful() or not result.testsRun:
        raise RuntimeError('Interface tests failed')
    manifest['tests_passed'] = result.testsRun
    if manifest['phase'] in ('equivalence', 'verify', 'preflight'):
        return
    # 同尺寸未训练网络，只比较完整决策成本，不评价控制效果。
    for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
        torch.manual_seed(11)
        model = Ensemble().to(device)
        obs = np.array([0., 1., 0.], dtype=np.float32)
        times, sequences = [], []
        for repeat in range(2):
            mpc = MPC(model, Config(), device, (1, 2, 3))
            actions = []
            for i in range(6):
                sync(device)
                start = perf_counter()
                actions.append(mpc.act(obs))
                sync(device)
                if i > 0:
                    times.append((perf_counter() - start) * 1000)
            sequences.append(actions)
        np.testing.assert_allclose(*sequences, atol=1e-6, rtol=0)
        manifest[device + '_probe'] = dict(**latency(times), actions=sequences)
        print(device, manifest[device + '_probe'], flush=True)


def stability(next_obs):
    theta = np.arctan2(next_obs[:, 1], next_obs[:, 0])
    ok = (np.abs(theta) <= np.pi / 12) & (np.abs(next_obs[:, 2]) <= 1)
    starts = np.flatnonzero(np.convolve(ok, np.ones(20), 'valid') == 20)
    return float(ok[-50:].mean()), int(starts[0] + 20) if len(starts) else None


def planning_gain(method, t, gain):
    # 评估端按授权传入 h，控制器不接收环境、工况、步数或实际力矩。
    if method == 'B':
        return 1.0
    if method == 'K':
        return gain
    if method == 'K10':
        return gain if t >= 10 else 1.0
    raise ValueError(f'Unknown planning method: {method}')


def trajectory_name(train_seed, checkpoint, gain, method, reset_seed):
    return f's{train_seed}_step{checkpoint}_g{gain}_{method}_{reset_seed}.npz'


def save_npz(path, **data):
    with path.open('xb') as stream:
        np.savez_compressed(stream, **data)


def fixed_mean(commands):
    """M 只在最近 10 条命令的 RMS 达到资格门槛时采用已知平均值。"""
    return .8 if len(commands) == WINDOW and rms(commands) >= MIN_RMS else 1.


@torch.inference_mode()
def episode(root, manifest, model, phase, seed, method, checkpoint, gain=None, *, schedule=None):
    c, seeds, device = manifest['config'], manifest['seeds'], manifest['device']
    if gain is None:
        gain = 1.0 if phase == 'train' else c['gain']
    if schedule is not None:
        assert method in ('B', 'M', 'A', 'R') and len(schedule['bits']) == c['steps']
        name = f"s{c['train_seed']}_step{checkpoint}_{schedule['order']}_{schedule['start']}_{method}_{seed}.npz"
    else:
        name = trajectory_name(c['train_seed'], checkpoint, gain, method, seed)
    if 'planner_seed' in c:
        name = f"p{c['planner_seed']}_" + name
    monitor = None
    if method == 'U':
        random = np.random.default_rng(seeds['random'][str(seed)])
    elif method in ('B', 'K', 'K10', 'A', 'D', 'R', 'E') or (method == 'M' and schedule is not None):
        planner = GraphMPC if c.get('cuda_graph') else MPC
        if method == 'E':
            planner = ExpectedMPC
        mpc = planner(model, Config(**c['planner']), device, seeds['cem_assignment_noise'][str(seed)])
        if method in ('A', 'D', 'R'):
            monitor = Monitor(model, method, c['threshold_D' if method == 'D' else 'threshold_R'])
    else:
        raise ValueError(f'Unknown method: {method}')
    render = phase == 'eval' and seed == c['render_seed'] and gain == 1. and schedule is None
    env = Actuator(gym.make(c['env'], render_mode='rgb_array' if render else None), gain)
    records, frames = [], []
    try:
        obs, _ = env.reset(seed=seed)
        if render:
            frames.append(env.render())
        for t in range(c['steps']):
            sync(device)
            start = perf_counter()
            if method == 'U':
                h = 1.0
                u = np.float32(random.uniform(-2, 2))
            else:
                if monitor:
                    decision = monitor.decision(timed=schedule is not None)
                    h = decision['model_gain']
                    decision_ms = (perf_counter() - start) * 1000
                elif method == 'M':
                    # 只读已发出的命令。固定均值是先验，不接收当前真实增益。
                    h = fixed_mean([r['u'] for r in records[-WINDOW:]])
                    decision_ms = (perf_counter() - start) * 1000
                else:
                    h = 1.0 if method == 'E' else planning_gain(method, t, gain)
                mpc.model_gain = h
                u = mpc.act(obs)
            sync(device)
            ms = (perf_counter() - start) * 1000
            record = dict(obs=obs, u=u, latency_ms=ms, model_gain=h)
            if method == 'M':
                record['monitor_ms'] = decision_ms
            if 'planner_seed' in c:
                record.update(train_seed=c['train_seed'], planner_seed=c['planner_seed'])
            if checkpoint or (phase == 'eval' and c.get('formal_entry')):
                # 原命令的预测只在执行后进入监测历史，不能用于本步选动作。
                start = perf_counter()
                x = torch.tensor([*obs, u], dtype=torch.float32, device=device)
                mean, var = model.predict(x.expand(model.members, 1, 4))
                delta = mean[:, 0].cpu().numpy()
                # 所有方法保留 h=1 的未修正预测。先对每个成员的下一速度限幅。
                raw_omega = float(obs[2]) + delta[:, 1].astype(float)
                record.update(delta_mean=delta, delta_var=var[:, 0].cpu().numpy(),
                              omega_raw=raw_omega, omega_bounded=np.clip(raw_omega, -8, 8),
                              prediction_ms=(perf_counter() - start) * 1000)
                if c.get('formal_entry'):
                    # U 的命令仍来自独立随机流，评估时只由冻结末模型旁路记录预测。
                    record.update(d=record['omega_bounded'].std(),
                                  prediction_checkpoint=checkpoint or c['checkpoints'][-1])
            action = np.array([u], dtype=np.float32)
            if schedule is not None:
                # 动作选定后才按步取真实增益，不在切换时重置监测器或规划热启动。
                env.gain = 1. if schedule['bits'][t] == '1' else .6
            nxt, raw, done, timeout, _ = env.step(action)
            if 'd' in record:
                residual = float(nxt[2]) - record['omega_bounded'].mean()
                record.update(residual=residual, e=abs(residual))
            if monitor:
                start = perf_counter()
                monitor.observe(obs, u, nxt, record['omega_bounded'])
                # 计入原命令预测、历史维护和实际估计，排除环境与写盘。
                update_ms = record['prediction_ms'] + (perf_counter() - start) * 1000
                record.update(**decision, monitor_ms=decision_ms + update_ms, latency_ms=ms + update_ms)
            theta = np.arctan2(float(obs[1]), float(obs[0]))
            cmd = reward(theta, float(obs[2]), float(u))
            record.update(next_obs=nxt, reward_env=raw, reward_cmd=cmd, terminated=done,
                          truncated=timeout, gain=env.gain, applied=env.action(action)[0])
            records.append(record)
            if render:
                frames.append(env.render())
            obs = nxt
            if done or timeout:
                break
    finally:
        env.close()
    data = {k: np.asarray([r[k] for r in records]) for k in records[0]}
    if schedule is not None and not monitor:
        # B 和 M 的残差仅用于离线诊断，不属于其控制成本。
        data.update(signals(data['next_obs'][:, 2], data['omega_bounded'], data['u']))
        data.update(triggered=np.zeros(t+1, bool), estimated=np.zeros(t+1, bool),
                    corrected=data['model_gain'] != 1., fit_ms=np.zeros(t+1))
        data.setdefault('monitor_ms', np.zeros(t+1))
    save_npz(root / phase / name, **data)
    if render:
        save_npz(root / 'frames' / name, frames=frames)
    assert len(records) == c['steps'] and timeout and not done
    fee = 0.001 * (data['u']**2 - data['applied']**2)
    np.testing.assert_allclose(data['reward_cmd'] + fee, data['reward_env'], rtol=0, atol=4e-6)
    fraction, first = stability(data['next_obs'])
    timing = latency(data['latency_ms'])
    row = dict(run_id=root.name, phase=phase, train_seed=c['train_seed'], reset_seed=seed,
               scenario={1.: 'normal', .8: 'attenuated', .6: 'strong'}[gain], gain=gain, trajectory=f'{phase}/{name}',
               method=method, checkpoint_step=checkpoint, steps=len(records),
               return_cmd=data['reward_cmd'].sum(), return_env=data['reward_env'].sum(),
               stable_fraction=fraction, time_to_stable=first, success=int(first is not None),
               gate_rate=0, effective_correction_rate=np.mean(data['model_gain'] != 1),
               latency_mean_ms=timing['mean_ms'], latency_p50_ms=timing['p50_ms'],
               latency_p95_ms=timing['p95_ms'], status='completed')
    if 'planner_seed' in c:
        row['planner_seed'] = c['planner_seed']
    if monitor or c.get('formal_entry'):
        row.update(eligible_rate=None, estimate_rate=None, monitor_mean_ms=None)
    if schedule is not None:
        row.update(order=schedule['order'], start=schedule['start'], schedule_sha256=schedule['schedule_sha256'],
                   scenario=schedule['order']+'_'+schedule['start'], gain=None,
                   fit_total_ms=data['fit_ms'].sum())
    if monitor or schedule is not None:
        row.update(eligible_rate=data['eligible'].mean(), gate_rate=data['triggered'].mean(),
                   estimate_rate=data['estimated'].mean(), monitor_mean_ms=data['monitor_ms'].mean())
    with (root / 'episodes.csv').open('a', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    print(f"{phase} {method} {seed} step={checkpoint} J={row['return_cmd']:.3f} "
          f"stable={fraction:.2f} hold={first} mean_ms={timing['mean_ms']:.2f}", flush=True)
    manifest['completed_episodes'] += 1
    save(root / 'manifest.json', manifest)
    return data


def load_frozen(path, c, device):
    model = Ensemble(c['planner']['members'], c['width']).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval().requires_grad_(False)


def train(root, manifest):
    c, seeds, device = manifest['config'], manifest['seeds'], manifest['device']
    for folder in ('train', 'eval', 'frames', 'checkpoints'):
        (root / folder).mkdir()
    torch.manual_seed(seeds['init'])
    model = Ensemble(c['planner']['members'], c['width']).to(device)
    groups = [dict(params=[w], weight_decay=d) for w, d in zip(model.weights, c['weight_decay'])]
    groups.append(dict(params=[*model.biases, model.max_logvar, model.min_logvar]))
    optimizer = torch.optim.Adam(groups, lr=c['lr'])
    rng = torch.Generator(device=device).manual_seed(seeds['bootstrap'])
    manifest['updates'] = []
    inputs, outputs = [], []
    for i, seed in enumerate(seeds['train']):
        data = episode(root, manifest, model, 'train', seed, 'B' if i else 'U', i * c['steps'])
        x = np.column_stack((data['obs'], data['u']))
        inputs.append(torch.as_tensor(x, dtype=torch.float32, device=device))
        outputs.append(targets(torch.as_tensor(data['obs'], device=device),
                               torch.as_tensor(data['next_obs'], device=device)))
        sync(device)
        start = perf_counter()
        loss = model.fit(torch.cat(inputs), torch.cat(outputs), optimizer, rng, c['epochs'], c['batch_size'])
        sync(device)
        step = (i + 1) * c['steps']
        update = dict(step=step, seconds=perf_counter() - start, mean_loss=loss)
        print(update, flush=True)
        manifest['updates'].append(update)
        if step in c['checkpoints']:
            torch.save(model.state_dict(), root / 'checkpoints' / f'{step}.pt')
        save(root / 'manifest.json', manifest)

    return step


def run(root, manifest):
    step = train(root, manifest)
    c, device = manifest['config'], manifest['device']
    # 最后一批也完成更新。重新加载冻结快照，评估路径不接收优化器或训练缓冲区。
    frozen = load_frozen(root / 'checkpoints' / f'{step}.pt', c, device)
    timings = []
    for seed in c['eval_seeds']:
        random = episode(root, manifest, frozen, 'eval', seed, 'U', 0)
        pets = episode(root, manifest, frozen, 'eval', seed, 'B', step)
        np.testing.assert_array_equal(random['obs'][0], pets['obs'][0])
        timings.extend(pets['latency_ms'])
    manifest['eval_latency'] = latency(timings)
    print(manifest['eval_latency'])


def compare_records(reference, actual, steps):
    fields = sorted(k for k in reference if not k.endswith('_ms'))
    for key in fields:
        np.testing.assert_array_equal(reference[key][:steps], actual[key][:steps], err_msg=key)
    return fields


def frozen_parent(manifest, baseline):
    c = manifest['config']
    parent = json.loads((baseline / 'manifest.json').read_text(encoding='utf8'))
    assert parent['status'] == 'completed' and parent['phase'] == 'run'
    assert parent['config'] == settings(c['train_seed']) and parent['seeds'] == seed_map(parent['config'])
    checkpoint = baseline / 'checkpoints' / '2000.pt'
    manifest.update(parent=baseline.name, model_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    checks={})
    return load_frozen(checkpoint, c, manifest['device'])


def intervention(root, manifest, baseline):
    c = manifest['config']
    model = frozen_parent(manifest, baseline)
    assert manifest['seeds'] == seed_map(settings(c['train_seed']))
    (root / 'eval').mkdir()
    for seed in c['eval_seeds']:
        records = {method: episode(root, manifest, model, 'eval', seed, method, 2000)
                   for method in c['methods']}
        b = records['B']
        for data in records.values():
            np.testing.assert_array_equal(b['obs'][0], data['obs'][0])
            raw = data['obs'][:, 2:3].astype(float) + data['delta_mean'][..., 1]
            np.testing.assert_array_equal(data['omega_raw'], raw)
            np.testing.assert_array_equal(data['omega_bounded'], np.clip(raw, -8, 8))
        if manifest['phase'] == 'equivalence':
            with (baseline / 'episodes.csv').open(encoding='utf8') as stream:
                row = next(r for r in csv.DictReader(stream) if r['phase'] == 'eval'
                           and r['method'] == 'B' and int(r['reset_seed']) == seed)
            with np.load(baseline / row.get('trajectory', f'eval/B_{seed}.npz')) as old:
                manifest['old_fields'] = compare_records(old, b, 200)
                compare_records(old, records['K'], 200)
            steps, other = 200, 'K'
        else:
            steps, other = 10, 'K10'
        fields = compare_records(b, records[other], steps)
        manifest['checks'][str(seed)] = dict(equal_steps=steps, fields=fields)
        save(root / 'manifest.json', manifest)
        print(f'B and {other} identical through t={steps-1} reset={seed}', flush=True)


def evaluate_frozen(root, manifest, baseline, diagnosis):
    """每组重新 reset。交换流只换规划器的三个发生器，不换训练权重。"""
    c, mode = manifest['config'], manifest['phase']
    model = frozen_parent(manifest, baseline)
    if mode == 'adaptive':
        meta = json.loads((diagnosis / 'manifest.json').read_text(encoding='utf8'))
        assert meta['phase'] == 'diagnose' and meta['status'] == 'completed'
        assert meta['protocol_sha256'] == manifest['protocol_sha256']
        assert meta['config']['inputs'][c['train_seed'] - 11] == baseline.name
        path = diagnosis / 'thresholds.json'
        thresholds = json.loads(path.read_text(encoding='utf8'))
        c.update(threshold_R=thresholds[str(c['train_seed'])]['R'], diagnosis=diagnosis.name,
                 thresholds_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        assert c['thresholds_sha256'] == meta['thresholds_sha256']
    phase = 'calibration' if mode == 'calibrate' else 'eval'
    (root / phase).mkdir()
    save(root / 'manifest.json', manifest)
    for gain in c['gains']:
        if mode == 'adaptive':
            from report import read_run
            index = c['train_seed'] - 11 + (2 if gain != 1 else 0)
            source, original = read_run(diagnosis.parent / meta['config']['inputs'][index])
            assert source['seeds'] == manifest['seeds']
        for seed in c['eval_seeds']:
            records = {m: episode(root, manifest, model, phase, seed, m, 2000, gain)
                       for m in c['methods']}
            if mode == 'swap':
                compare_records(records['B'], records['K10'], WINDOW)
                manifest['checks'][str(seed)] = dict(equal_steps=WINDOW)
            if mode == 'adaptive':
                # 在控制回合结束后核验旧 B 的所有共有字段，避免参考轨迹参与决策。
                b = {k: v for k, v in original['B', seed].items() if k != 'path'}
                for method, z in records.items():
                    changed = np.flatnonzero(z['corrected'])
                    prefix = int(changed[0]) if len(changed) else c['steps']
                    assert prefix >= WINDOW
                    compare_records(b, z, prefix)
                    manifest['checks'][f'{gain}/{seed}/{method}'] = dict(equal_steps=prefix)


def main():
    from formal import MODES, execute
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['check', 'verify', 'run', 'plot', 'equivalence', 'shift', 'report',
                                         'calibrate', 'diagnose', 'adaptive', 'swap', 'expect', 'control', *MODES])
    parser.add_argument('root', type=Path)
    parser.add_argument('--train-seed', type=int)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--inputs', nargs='+', type=Path)
    parser.add_argument('--diagnosis', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'],
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    root = args.root
    if args.mode in MODES:
        execute(args)
        return
    if args.train_seed is None:
        args.train_seed = 11
    if args.train_seed not in (11, 12):
        parser.error('Development mode requires a development seed')
    if args.mode == 'plot':
        from plots import plot_run
        plot_run(root)
        return
    c = settings(args.train_seed)
    offline = {'report': 4, 'diagnose': 6, 'control': 10}
    frozen = ('calibrate', 'adaptive', 'swap', 'expect')
    if args.mode in offline:
        if len(args.inputs or []) != offline[args.mode]:
            parser.error(f'{args.mode} requires {offline[args.mode]} folders after --inputs')
        args.device = 'cpu'
    if args.mode in ('equivalence', 'shift', *frozen):
        if args.baseline is None:
            parser.error('--baseline is required for frozen evaluation')
        c.update(render_seed=None, methods=['B', 'K'], checkpoint_step=2000)
        if args.mode in frozen:
            c.update(planner_seed=args.train_seed, methods=['B'], gains=[1.])
            if args.mode == 'calibrate':
                c.update(eval_seeds=list(range(1200, 1210)))
            elif args.mode == 'swap':
                c.update(gain=.8, gains=[.8], planner_seed=12 if args.train_seed == 11 else 11,
                         methods=['B', 'K10'], delay_steps=WINDOW)
            elif args.mode == 'expect':
                c.update(methods=['E'], propagation='PE-E', states_per_candidate=1)
            else:
                if args.diagnosis is None:
                    parser.error('adaptive requires --diagnosis')
                del c['gain']
                c.update(gains=[1., .8], methods=['A', 'R'])
        elif args.mode == 'equivalence':
            c.update(eval_seeds=[1100])
        else:
            c.update(gain=0.8, methods=['B', 'K', 'K10'], delay_steps=10)
    torch.set_num_threads(c['threads'])
    torch.use_deterministic_algorithms(True)
    root.mkdir(parents=True)
    start = perf_counter()
    manifest = snapshot(root, args.mode, args.device, c)
    if args.mode == 'equivalence':
        manifest['seeds'] = seed_map(settings(args.train_seed))
    if args.mode == 'swap':
        stream_map = seed_map(settings(c['planner_seed']))['cem_assignment_noise']
        for reset in c['eval_seeds']:
            manifest['seeds']['cem_assignment_noise'][str(reset)] = stream_map[str(reset)]
    if args.mode in offline:
        from report import PERIODS
        manifest.update(config=dict(inputs=[p.name for p in args.inputs], periods=PERIODS,
                                    saturation=1.99, hold_steps=20, angle_deg=15, omega=1),
                        seeds=dict(train=[11, 12], eval=c['eval_seeds']))
    if args.mode in ('diagnose', 'adaptive'):
        manifest['config'].update(window=WINDOW, penalty=PENALTY, grid=GRID.tolist(),
                                  min_command_rms=MIN_RMS, member_omega_clip=8.)
    if args.mode == 'diagnose':
        manifest['seeds']['calibration'] = list(range(1200, 1210))
        manifest['config'].update(quantile='linear', q=.95, q_low=.5, strict_alarm=True)
    path = root / 'manifest.json'
    save(path, manifest)
    try:
        if args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        if args.mode in ('check', 'verify'):
            check(root, manifest)
        elif args.mode == 'run':
            run(root, manifest)
        elif args.mode in frozen:
            evaluate_frozen(root, manifest, args.baseline, args.diagnosis)
        elif args.mode == 'diagnose':
            from diagnosis import diagnose
            diagnose(root, args.inputs)
            manifest.update(input_episodes=52, new_env_steps=0,
                            thresholds_sha256=hashlib.sha256((root / 'thresholds.json').read_bytes()).hexdigest())
        elif args.mode == 'control':
            from control_report import report
            report(root, args.inputs)
            manifest.update(input_episodes=160, new_env_steps=0)
        elif args.mode == 'report':
            from report import report
            report(root, args.inputs)
            manifest.update(input_episodes=80, new_env_steps=0)
        else:
            if args.mode == 'equivalence':
                check(root, manifest)
            intervention(root, manifest, args.baseline)
        manifest['status'] = 'completed'
    except BaseException:
        manifest.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        if args.device == 'cuda':
            manifest['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
            manifest['peak_reserved_mib'] = torch.cuda.max_memory_reserved() / 2**20
        manifest.update(finished_at=timestamp(), wall_s=perf_counter() - start)
        save(path, manifest)


if __name__ == '__main__':
    main()
