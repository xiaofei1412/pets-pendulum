"""Pendulum-v1 development run. Execute from the repository directory."""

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

from model import Ensemble, targets
from planner import Config, MPC, reward


class Actuator(gym.ActionWrapper):
    def __init__(self, env, gain=1.0):
        super().__init__(env)
        self.gain = gain

    def action(self, action):
        return np.clip(self.gain * action, -2, 2)


def settings():
    return dict(env='Pendulum-v1', gain=1., train_seed=11, steps=200, episodes=10,
                checkpoints=[200, 600, 1000, 2000], eval_seeds=list(range(1100, 1108)),
                render_seed=1100, width=128, epochs=10, batch_size=64, lr=1e-3,
                weight_decay=[1e-4, 2.5e-4, 2.5e-4, 5e-4], planner=asdict(Config()),
                bootstrap='per update', propagation='balanced TS1', threads=8)


def seed_map(c):
    def derive(stream, index=0):
        return int(np.random.SeedSequence([c['train_seed'], stream, index]).generate_state(1)[0])

    train = [derive(0, i) for i in range(c['episodes'])]
    resets = train + c['eval_seeds']
    assert len(set(resets)) == len(resets)
    assert not set(train).intersection([*range(2100, 2110), *range(3100, 3108)])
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
                command='python ' + ' '.join(sys.argv), protocol='v0.1',
                protocol_sha256=hashlib.sha256(plan.read_bytes()).hexdigest() if plan.exists() else None,
                source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in code.iterdir()},
                config=c, seeds=seed_map(c), python=sys.version, os=platform.platform(),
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
            suite = unittest.defaultTestLoader.loadTestsFromName('test_pets')
            result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    print((root / 'tests.log').read_text(encoding='utf8'))
    if not result.wasSuccessful() or not result.testsRun:
        raise RuntimeError('M0 tests failed')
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


@torch.inference_mode()
def episode(root, manifest, model, phase, seed, method, checkpoint):
    c, seeds, device = manifest['config'], manifest['seeds'], manifest['device']
    render = phase == 'eval' and seed == c['render_seed']
    env = Actuator(gym.make(c['env'], render_mode='rgb_array' if render else None), c['gain'])
    random = np.random.default_rng(seeds['random'][str(seed)])
    if method == 'B':
        mpc = MPC(model, Config(**c['planner']), device, seeds['cem_assignment_noise'][str(seed)])
    records, frames = [], []
    try:
        obs, _ = env.reset(seed=seed)
        if render:
            frames.append(env.render())
        for t in range(c['steps']):
            sync(device)
            start = perf_counter()
            u = mpc.act(obs) if method == 'B' else np.float32(random.uniform(-2, 2))
            sync(device)
            ms = (perf_counter() - start) * 1000
            record = dict(obs=obs, u=u, latency_ms=ms)
            if checkpoint:
                # 记录端只用当前观测和已选命令。额外诊断预测不参与控制决策。
                start = perf_counter()
                x = torch.tensor([*obs, u], dtype=torch.float32, device=device)
                mean, var = model.predict(x.expand(model.members, 1, 4))
                record.update(delta_mean=mean[:, 0].cpu().numpy(), delta_var=var[:, 0].cpu().numpy(),
                              prediction_ms=(perf_counter() - start) * 1000)
            action = np.array([u], dtype=np.float32)
            nxt, raw, done, timeout, _ = env.step(action)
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
    name = f'{method}_{seed}.npz'
    np.savez_compressed(root / phase / name, **data)
    if render:
        np.savez_compressed(root / 'frames' / name, frames=frames)
    assert len(records) == c['steps'] and timeout and not done
    np.testing.assert_allclose(data['reward_cmd'], data['reward_env'], rtol=0, atol=4e-6)
    fraction, first = stability(data['next_obs'])
    timing = latency(data['latency_ms'])
    row = dict(run_id=root.name, phase=phase, train_seed=c['train_seed'], reset_seed=seed,
               scenario='normal', method=method, checkpoint_step=checkpoint, steps=len(records),
               return_cmd=data['reward_cmd'].sum(), return_env=data['reward_env'].sum(),
               stable_fraction=fraction, time_to_stable=first, success=int(first is not None),
               gate_rate=0, effective_correction_rate=0, latency_p50_ms=timing['p50_ms'],
               latency_p95_ms=timing['p95_ms'], status='completed')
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


def run(root, manifest):
    c, seeds, device = manifest['config'], manifest['seeds'], manifest['device']
    for folder in ('train', 'eval', 'frames', 'checkpoints'):
        (root / folder).mkdir()
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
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

    # 最后一批也完成更新。重新加载冻结快照，评估路径不接收优化器或训练缓冲区。
    frozen = Ensemble(model.members, c['width']).to(device)
    frozen.load_state_dict(torch.load(root / 'checkpoints' / f'{step}.pt', map_location=device,
                                      weights_only=True))
    frozen.eval().requires_grad_(False)
    timings = []
    for seed in c['eval_seeds']:
        random = episode(root, manifest, frozen, 'eval', seed, 'U', 0)
        pets = episode(root, manifest, frozen, 'eval', seed, 'B', step)
        np.testing.assert_array_equal(random['obs'][0], pets['obs'][0])
        timings.extend(pets['latency_ms'])
    manifest['eval_latency'] = latency(timings)
    if device == 'cuda':
        manifest['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
        manifest['peak_reserved_mib'] = torch.cuda.max_memory_reserved() / 2**20
    print(manifest['eval_latency'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['check', 'run', 'plot'])
    parser.add_argument('root', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'],
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    root = args.root
    if args.mode == 'plot':
        from plots import plot_run
        plot_run(root)
        return
    c = settings()
    torch.set_num_threads(c['threads'])
    torch.use_deterministic_algorithms(True)
    root.mkdir(parents=True)
    start = perf_counter()
    manifest = snapshot(root, args.mode, args.device, c)
    path = root / 'manifest.json'
    save(path, manifest)
    try:
        if args.mode == 'check':
            check(root, manifest)
        else:
            run(root, manifest)
        manifest['status'] = 'completed'
    except BaseException:
        manifest.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        manifest.update(finished_at=timestamp(), wall_s=perf_counter() - start)
        save(path, manifest)


if __name__ == '__main__':
    main()
