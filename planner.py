"""Balanced TS1, cross-entropy search and receding-horizon control."""

import math
from dataclasses import dataclass

import torch

from model import wrap


@dataclass(frozen=True)
class Config:
    members: int = 5
    particles: int = 20
    horizon: int = 25
    population: int = 200
    elites: int = 20
    iterations: int = 4
    alpha: float = 0.1


def reward(theta, omega, u):
    """theta 已回绕到 [-π, π]，u 是本步命令，单位 N·m。"""
    return -(theta**2 + 0.1 * omega**2 + 0.001 * u**2)


class MPC:
    def __init__(self, model, cfg, device, seeds):
        assert cfg.particles % cfg.members == 0
        self.model, self.cfg, self.device = model, cfg, device
        self.cem, self.assignment, self.noise = [
            torch.Generator(device=device).manual_seed(s) for s in seeds
        ]
        self.mean = torch.zeros(cfg.horizon, device=device)
        self.model_gain = 1.0

    def score(self, state, actions):
        """[θ, ω], [候选, 时域] -> 每条序列的粒子平均累计回报。"""
        n, h = actions.shape
        p, b = self.cfg.particles, self.cfg.members
        order = torch.rand(h, n, p, generator=self.assignment, device=self.device).argsort(-1)
        noise = torch.randn(h, b, n * p // b, 2, generator=self.noise, device=self.device)
        return self.rollout(state, actions, order, noise, self.model_gain)

    def rollout(self, state, actions, order, noise, gain):
        n, h = actions.shape
        p, b = self.cfg.particles, self.cfg.members
        particles = state.expand(n, p, 2)
        total = actions.new_zeros(n)
        for t in range(h):
            # 只在同一候选内部重排，每个网络分到 p/b 个粒子，共享本步动作。
            shuffled = particles.gather(1, order[t, ..., None].expand(-1, -1, 2))
            grouped = shuffled.view(n, b, p // b, 2).transpose(0, 1)
            theta, omega = grouped.unbind(-1)
            u = actions[:, t, None].expand_as(theta)
            # Gymnasium 先计当前状态的奖励。按步对粒子求均值后无需恢复粒子编号。
            total += reward(theta, omega, u).mean((0, 2))
            # 增益只进入预演的动力学。代价、精英更新及实际命令都用原 u。
            model_u = u * gain
            x = torch.stack((theta.cos(), theta.sin(), omega, model_u), -1).reshape(b, -1, 4)
            mean, var = self.model.predict(x)
            delta = (mean + var.sqrt() * noise[t]).view_as(grouped)
            after = torch.stack((wrap(theta + delta[..., 0]),
                                 (omega + delta[..., 1]).clamp(-8, 8)), -1)
            particles = after.transpose(0, 1).reshape(n, p, 2)
        return total

    def optimize(self, state):
        c = self.cfg
        mean, var = self.mean, torch.ones_like(self.mean)
        for _ in range(c.iterations):
            # 逆 CDF 采样 ±2 标准差的截断高斯，方差受最近动作边界约束。
            uniform = torch.rand(c.population, c.horizon, generator=self.cem, device=self.device)
            z = math.sqrt(2) * torch.erfinv((2 * uniform - 1) * math.erf(math.sqrt(2)))
            std = torch.minimum(var.sqrt(), (2 - mean.abs()) / 2)
            actions = (mean + std * z).clamp(-2, 2)
            elite = actions[self.score(state, actions).topk(c.elites).indices]
            mean = c.alpha * mean + (1 - c.alpha) * elite.mean(0)
            var = c.alpha * var + (1 - c.alpha) * elite.var(0, correction=0)
        return mean

    @torch.inference_mode()
    def act(self, obs):
        state = torch.tensor([math.atan2(obs[1], obs[0]), obs[2]],
                             dtype=torch.float32, device=self.device)
        plan = self.optimize(state)
        self.mean = torch.cat((plan[1:], plan.new_zeros(1)))
        return plan[0].item()


class GraphMPC(MPC):
    """只重放固定形状的粒子计算。每轮的采样、分派和精英更新仍在图外。"""

    def rollout(self, state, actions, order, noise, gain):
        if not hasattr(self, 'buffers'):
            # 首轮直接用于本次 CEM，兼作预热，不另抽随机数或模拟额外候选。
            self.buffers = (state.clone(), actions.clone(), order.clone(), noise.clone(), state.new_tensor(gain))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                result = super().rollout(*self.buffers)
            torch.cuda.current_stream().wait_stream(stream)
            return result
        for dest, src in zip(self.buffers, (state, actions, order, noise)):
            dest.copy_(src)
        self.buffers[-1].fill_(gain)
        if not hasattr(self, 'graph'):
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.scores = super().rollout(*self.buffers)
        self.graph.replay()
        return self.scores


class ExpectedMPC(MPC):
    """PE-E 消融沿用同一 CEM，只把每个候选的传播改为一条均值轨迹。"""

    def score(self, state, actions):
        n, horizon = actions.shape
        theta, omega = state.expand(n, 2).unbind(-1)
        total = actions.new_zeros(n)
        for t in range(horizon):
            u = actions[:, t]
            total += reward(theta, omega, u)
            x = torch.stack((theta.cos(), theta.sin(), omega, u), -1)
            mean, _ = self.model.predict(x.expand(self.cfg.members, -1, -1))
            delta = mean.mean(0)
            theta = wrap(theta + delta[:, 0])
            omega = (omega + delta[:, 1]).clamp(-8, 8)
        return total
