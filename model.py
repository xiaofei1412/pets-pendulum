"""Probabilistic ensemble for Pendulum observation increments."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def wrap(theta):
    return torch.atan2(theta.sin(), theta.cos())


def targets(obs, next_obs):
    # 先求弧度差再回绕，179° 到 -179° 是 +2°。
    theta = torch.atan2(obs[..., 1], obs[..., 0])
    after = torch.atan2(next_obs[..., 1], next_obs[..., 0])
    return torch.stack((wrap(after - theta), next_obs[..., 2] - obs[..., 2]), -1)


class Ensemble(nn.Module):
    def __init__(self, members=5, width=128):
        super().__init__()
        self.members = members
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for inputs, outputs in [(4, width), (width, width), (width, width), (width, 4)]:
            # 第一个维度是独立网络，用一次批量矩阵乘法并行计算。
            w = torch.empty(members, inputs, outputs)
            nn.init.uniform_(w, -1 / math.sqrt(inputs), 1 / math.sqrt(inputs))
            self.weights.append(nn.Parameter(w))
            self.biases.append(nn.Parameter(torch.zeros(members, 1, outputs)))
        self.max_logvar = nn.Parameter(torch.full((2,), 0.5))
        self.min_logvar = nn.Parameter(torch.full((2,), -10.0))
        for name, size in [('x', 4), ('y', 2)]:
            self.register_buffer(name + '_mean', torch.zeros(size))
            self.register_buffer(name + '_std', torch.ones(size))

    def forward(self, x):
        z = (x - self.x_mean) / self.x_std
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = torch.baddbmm(b, z, w)
            if i < 3:
                z = F.silu(z)
        mean, raw = z.chunk(2, -1)
        upper = self.max_logvar - F.softplus(self.max_logvar - raw)
        return mean, self.min_logvar + F.softplus(upper - self.min_logvar)

    def predict(self, x):
        """[ensemble, batch, 4] -> Δθ, Δω 的均值与方差，单位 rad 和 rad/s。"""
        mean, logvar = self(x)
        # y = a*z + b，方差须乘 a²，不能只乘标准差。
        return mean * self.y_std + self.y_mean, logvar.exp() * self.y_std.square()

    def fit(self, x, y, optimizer, rng, epochs, batch_size):
        """只接收已结束的训练回合。热启动权重和 Adam，每次更新重抽一次。"""
        for data, mean, std in [(x, self.x_mean, self.x_std), (y, self.y_mean, self.y_std)]:
            mean.copy_(data.mean(0))
            std.copy_(data.std(0, correction=0).clamp_min(1e-6))
        y = (y - self.y_mean) / self.y_std
        size = (self.members, len(x))
        bootstrap = torch.randint(len(x), size, generator=rng, device=x.device)
        losses = []
        for _ in range(epochs):
            order = torch.rand(size, generator=rng, device=x.device).argsort(1)
            for idx in bootstrap.gather(1, order).split(batch_size, 1):
                mean, logvar = self(x[idx])
                nll = (mean - y[idx]).square() * (-logvar).exp() + logvar
                loss = nll.mean((1, 2)).sum() + 0.01 * (self.max_logvar - self.min_logvar).sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
        return torch.stack(losses).mean().item()
