"""Train and evaluate from a clean checkout without the original run archives."""
import argparse
from pathlib import Path
from statistics import mean

import experiment as ex
import torch
from diagnosis import calibrate
from formal import CALIBRATION, EVAL, TRAINS, keys, settings, stream_map
from m5 import METHODS, RESETS, schedule


def batch(path, config, device):
    path.mkdir(parents=True, exist_ok=False)
    return dict(config=config, device=device, seeds=stream_map(config, config['train_seed']),
                completed_episodes=0, status='running', torch=str(torch.__version__))


def collect(root, seed, device):
    # 训练一次。早期评估、阈值校准和最终控制都不能把评估轨迹写回训练集。
    c = settings(seed, EVAL, CALIBRATION, device)
    c['render_seed'] = None
    path = root / 'constant'
    run = batch(path, c, device)
    for phase in ('early', 'calibration'):
        (path / phase).mkdir()
    last = ex.train(path, run)
    second = TRAINS[(TRAINS.index(seed) + 1) % len(TRAINS)]
    baseline, comparisons, _ = keys(c, run['seeds'], second)
    models = {n: ex.load_frozen(path / 'checkpoints' / f'{n}.pt', c, device)
              for n in c['checkpoints']}
    history, rewards = [], {}

    def evaluate(job):
        phase, reset = job['phase'], job['reset_seed']
        step, method = job['checkpoint_step'], job['method']
        z = ex.episode(path, run, models[step or last], phase, reset, method, step, job['gain'])
        if phase == 'calibration':
            history.append(z)
        if phase == 'eval':
            rewards[job['planner_seed'], job['gain'], method, reset] = float(z['reward_cmd'].sum())

    for job in baseline:
        if job['phase'] != 'train':
            evaluate(job)
    limits = calibrate(history, seed, True, [])
    c.update(threshold_D=limits['D'], threshold_R=limits['R'])
    run['thresholds'] = limits
    # 第二流只替换规划器的三个随机数流，仍绑定同一模型和校准结果。
    streams = {p: stream_map(c, p) for p in (seed, second)}
    for job in comparisons:
        c['planner_seed'] = job['planner_seed']
        run['seeds'] = streams[c['planner_seed']]
        evaluate(job)
    c['planner_seed'], run['seeds'] = seed, streams[seed]
    run.update(second_planner=second, status='completed')
    ex.save(path / 'manifest.json', run)
    delta = mean(rewards[seed, .8, 'R', i] - rewards[seed, .8, 'B', i] for i in EVAL)

    # 时变实验使用独立初态，单独记账。固定均值组不知道当步的实际增益。
    path = root / 'switching'
    trial = batch(path, dict(c, eval_seeds=list(RESETS)), device)
    (path / 'eval').mkdir()
    terms = []
    for reset in RESETS:
        for seq in schedule(seed, reset):
            score = {}
            for method in METHODS:
                z = ex.episode(path, trial, models[last], 'eval', reset, method, last, schedule=seq)
                score[method] = float(z['reward_cmd'].sum())
            sign = 1 if seq['order'] == 'block' else -1
            terms.append(sign * (score['A'] - score['M']))
    assert run['completed_episodes'] == 168 and trial['completed_episodes'] == 128
    trial['status'] = 'completed'
    ex.save(path / 'manifest.json', trial)
    return dict(seed=seed, primary=delta, T=sum(terms) / (2 * len(RESETS)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new directory, never overwritten')
    parser.add_argument('--seed', type=int, choices=TRAINS, help='only one model, not the full study')
    parser.add_argument('--device', choices=['cpu', 'cuda'],
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(ex.settings()['threads'])
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for s in (TRAINS if args.seed is None else [args.seed]):
        results.append(collect(args.output / str(s), s, args.device))
        ex.save(args.output / 'results.json', dict(models=results,
                primary=mean(v['primary'] for v in results), T=mean(v['T'] for v in results)))
    print((args.output / 'results.json').read_text(encoding='utf8'))
