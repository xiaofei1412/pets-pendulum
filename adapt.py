"""Causal actuator gain estimation from completed transitions only."""

from collections import deque
from time import perf_counter

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view


WINDOW = 10
MIN_RMS = 0.25
PENALTY = 0.001
GRID = np.arange(20, 9, -1) / 20  # 倒序让 argmin 平分时优先选择更接近 1 的候选。


@torch.inference_mode()
def predictions(model, obs, u):
    """给定命令下的下一角速度，返回 [步, 候选增益, 成员]，单位 rad/s，尚未限幅。"""
    x = np.empty((len(u), len(GRID), 4), dtype=np.float32)
    x[..., :3] = obs[:, None, :]
    x[..., 3] = u[:, None] * GRID
    batch = torch.as_tensor(x.reshape(-1, 4), device=next(model.parameters()).device)
    mean, _ = model.predict(batch.expand(model.members, -1, -1))
    delta = mean[..., 1].cpu().numpy().T.reshape(len(u), len(GRID), model.members)
    return obs[:, None, 2:3].astype(float) + delta


def best_gain(history):
    """最后两维是候选和历史时间。每条误差都来自先限幅后平均的成员点预测。"""
    loss = np.mean(history**2, axis=-1) + PENALTY * (GRID - 1)**2
    return GRID[loss.argmin(axis=-1)]


def fit(errors):
    # t 对应窗口 [t-W, t)，最后一条只供评分，不能反过来进入估计。
    return best_gain(sliding_window_view(errors[:-1], WINDOW, axis=0))


def rms(values):
    return np.sqrt(np.mean(np.square(values, dtype=float), axis=-1))


def signals(obs_omega_next, bounded, u):
    """单步误差在执行后可见，窗口量在本步行动前可见。"""
    residual = obs_omega_next - bounded.mean(axis=1)
    d, e = bounded.std(axis=1), abs(residual)
    scores = {}
    for name, values in zip('DRC', (d, e, u)):
        scores[name] = np.r_[np.full(WINDOW, np.nan), rms(sliding_window_view(values[:-1], WINDOW))]
    return dict(d=d, e=e, residual=residual, eligible=scores['C'] >= MIN_RMS, **scores)


class Monitor:
    """每次 reset 新建。接口只接收观测、命令和固定模型基于原命令的预测。"""

    def __init__(self, model, method, threshold):
        if method not in ('A', 'D', 'R'):
            raise ValueError(method)
        self.model, self.method, self.threshold = model, method, threshold
        self.history = deque(maxlen=WINDOW)

    def observe(self, obs, u, nxt, bounded):
        self.history.append((obs.copy(), u, float(nxt[2]), bounded.std(), nxt[2] - bounded.mean()))

    def decision(self, *, timed=False):
        d = r = c = np.nan
        h = 1.
        full = len(self.history) == WINDOW
        if full:
            obs, u, after, spread, residual = zip(*self.history)
            d, r, c = map(rms, (spread, residual, u))
        eligible = bool(c >= MIN_RMS)
        score = d if self.method == 'D' else r
        triggered = full and (self.method == 'A' or bool(score > self.threshold))
        estimated = eligible and triggered
        fit_ms = 0.
        if estimated:
            if timed:
                start = perf_counter()
            raw = predictions(self.model, np.asarray(obs), np.asarray(u))
            error = np.asarray(after)[:, None] - raw.clip(-8, 8).mean(axis=-1)
            h = float(best_gain(error.T))
            if timed:
                fit_ms = (perf_counter() - start) * 1000
        result = dict(D=d, R=r, C=c, eligible=eligible, triggered=triggered, estimated=estimated,
                      estimate=h, corrected=h != 1., model_gain=h)
        if timed:
            result['fit_ms'] = fit_ms
        return result
