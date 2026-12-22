"""从 M1 的独立评估记录和 Gymnasium 原始帧重画图，无需模型或环境。"""

import csv
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


COLORS = {"U": "#B55422", "B": "#006E70"}
LABELS = {"U": "U   Random", "B": "B   PETS"}
INK = "#152D41"
MUTED = "#4B6271"
DEMO = 1100


def _figure(row, title, height=6.8):
    fig = Figure(figsize=(12, height), dpi=160)
    FigureCanvasAgg(fig)
    fig.text(.05, .92, title, size=20, weight="bold", color=INK)
    for method, x in (("U", .73), ("B", .87)):
        fig.text(x, .925, LABELS[method], color=COLORS[method], size=12, weight="bold")
    fig.text(.05, .035, f"Pendulum-v1    /    Train seed {row['train_seed']}    /    {row['run_id']}",
             size=10, color=MUTED)
    return fig


def _axes(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, labelcolor=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E0E8EB")


def _paired(rows, seeds):
    fig = _figure(rows["B", seeds[0]], "Paired evaluation by reset seed")
    left, right = fig.subplots(1, 2, sharey=True, width_ratios=(1.7, 1))
    fig.subplots_adjust(left=.10, right=.97, top=.78, bottom=.20, wspace=.14)
    for ax, title in zip((left, right), ("200-step command return", "Last 50 steps in range")):
        _axes(ax)
        ax.set_title(title, loc="left", pad=12, size=13, color=INK)
    left.set_yticks(range(len(seeds)), seeds)
    left.set_ylim(len(seeds) - .5, -.5)
    for i, seed in enumerate(seeds):
        returns = {m: float(rows[m, seed]["return_cmd"]) for m in COLORS}
        left.plot(list(returns.values()), [i, i], color="#C6D4D9", lw=2)
        for j, m in enumerate(sorted(returns, key=returns.get)):
            value = returns[m]
            left.plot(value, i, "o", color=COLORS[m], ms=8)
            left.annotate(f"{value:.1f}", (value, i), xytext=(-9 if j == 0 else 9, 0),
                          textcoords="offset points", va="center", ha="right" if j == 0 else "left",
                          color=COLORS[m])
        for m, y in (("U", i + .18), ("B", i - .18)):
            fraction = float(rows[m, seed]["stable_fraction"])
            right.barh(y, fraction, height=.22, color=COLORS[m])
            right.text(fraction + .025, y, f"{fraction:.0%}", va="center", color=COLORS[m])
    left.margins(x=.17)
    right.set(xlim=(0, 1.2), xticks=[0, .25, .50, .75, 1])
    right.xaxis.set_major_formatter(PercentFormatter(1))
    fig.text(.05, .10, "Each pair starts from the same state. A step counts when |θ| ≤ 15° and |ω| ≤ 1 rad/s.",
             color=MUTED, size=11)
    return fig


def _frames(root, rows, states):
    fig = _figure(rows["B", DEMO], f"Synchronized frames   /   Reset {DEMO}", 8.4)
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=.21, right=.97, bottom=.18, top=.81, hspace=.28, wspace=.04)
    # 只用 B 选取中间时刻，U 严格对齐；末帧固定，不能按是否成功挑帧。
    angle = np.abs(states["B"][0])
    crossings = np.flatnonzero((angle[:-2] > 60) & (angle[1:-1] <= 60)) + 1
    mid = int(crossings[0]) if crossings.size else 100
    rule = ("Middle frame uses the first PETS crossing into |θ| ≤ 60°."
            if crossings.size else "No PETS crossing into |θ| ≤ 60° before the last frame. Midpoint shown.")
    for i, m in enumerate(("B", "U")):
        row = rows[m, DEMO]
        y = .70 - .35 * i
        fig.text(.05, y, LABELS[m], size=15, weight="bold", color=COLORS[m])
        fig.text(.05, y - .05, f"{float(row['return_cmd']):.1f} return", size=12, color=INK)
        fig.text(.05, y - .09, f"{float(row['stable_fraction']):.0%} in range", size=12, color=INK)
        theta, omega = states[m]
        with np.load(root / "frames" / Path(row.get("trajectory", f"{m}_{DEMO}.npz")).name) as data:
            frames = data["frames"]
            for ax, t in zip(axes[i], (0, mid, 200)):
                ax.imshow(frames[t])
                ax.set(xticks=[], yticks=[])
                ax.spines[:].set_color("#D2DEE4")
                if i == 0:
                    ax.set_title(f"Step {t}", color=INK, size=13, pad=10)
                ax.set_xlabel(f"{theta[t]:.1f}°     {omega[t]:+.2f} rad/s", color=INK)
    fig.text(.05, .085, rule + "   Range over the last 50 steps uses |θ| ≤ 15° and |ω| ≤ 1 rad/s.", color=MUTED)
    return fig


def _trajectory(row, states, actions):
    fig = _figure(row, f"Closed-loop traces   /   Reset {row['reset_seed']}", 7.6)
    axes = fig.subplots(3, 1, sharex=True)
    fig.subplots_adjust(left=.14, right=.96, bottom=.17, top=.82, hspace=.18)
    for ax, label, limit, band in zip(axes, ("Angle (°)", "Velocity (rad/s)", "Torque (N·m)"),
                                      (180, 8, 2), (15, 1, 0)):
        _axes(ax)
        ax.set_ylabel(label, color=INK, labelpad=10)
        ax.set(xlim=(0, 200), ylim=(-1.08 * limit, 1.08 * limit), yticks=np.linspace(-limit, limit, 5))
        if band:
            ax.axhspan(-band, band, color="#E1F0EE")
    for m, color in COLORS.items():
        angle, omega = states[m]
        # ±180° 回绕处断线，避免画出穿过直立位置的假轨迹。
        cuts = np.flatnonzero(np.abs(np.diff(angle)) > 180) + 1
        steps = np.arange(len(angle), dtype=float)
        axes[0].plot(np.insert(steps, cuts, np.nan), np.insert(angle, cuts, np.nan), color=color)
        axes[1].plot(steps, omega, color=color)
        axes[2].stairs(actions[m], steps, baseline=None, color=color)
    axes[2].set_xlabel("Environment step", color=INK)
    step = row["time_to_stable"]
    status = f"PETS completed its first 20-step hold at step {step}." if step else "PETS never held for 20 steps."
    fig.text(.05, .855, status + "    Shaded bands mark ±15° and ±1 rad/s.", color=MUTED)
    return fig


def plot_run(root: Path):
    """绘制配对结果、预先指定的同初态示例，以及所有 PETS 未达标轨迹。"""
    out = root / "figures"
    out.mkdir(exist_ok=True)
    with (root / "episodes.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {(r["method"], int(r["reset_seed"])): r for r in csv.DictReader(stream) if r["phase"] == "eval"}
    seeds = sorted({seed for _, seed in rows})
    _paired(rows, seeds).savefig(out / "paired.png")
    for seed in seeds:
        row = rows["B", seed]
        if seed != DEMO and row["time_to_stable"]:
            continue
        states, actions = {}, {}
        for m in COLORS:
            with np.load(root / rows[m, seed].get("trajectory", f"eval/{m}_{seed}.npz")) as data:
                obs = np.vstack((data["obs"][0], data["next_obs"]))
                states[m] = np.degrees(np.arctan2(obs[:, 1], obs[:, 0])), obs[:, 2]
                actions[m] = data["u"]
        _trajectory(row, states, actions).savefig(out / f"trajectory_{seed}.png")
        if seed == DEMO:
            _frames(root, rows, states).savefig(out / f"frames_{seed}.png")


def plot_intervention(root: Path):
    """M2a 开发集。只取全回合差值，按训练种子和初态配对展示。"""
    with (root / "paired.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["period"] == "all"]
    columns = {"k_b": "K − B", "k10_b": "K10 − B", "k_k10": "K − K10", "b_shift": "B(0.8) − B(1)"}
    fig = Figure(figsize=(14.4, 8.8), dpi=160)
    FigureCanvasAgg(fig)
    fig.text(.045, .925, "Paired differences in 200-step command return", size=21, weight="bold", color=INK)
    fig.text(.955, .93, "Higher is better →", ha="right", size=13, weight="bold", color=COLORS["B"])
    fig.text(.045, .872, "Actuator gain is 0.8 except for B(1). B assumes full strength. "
             "K knows the gain from t = 0 and K10 from t = 10.", color=MUTED, size=12)
    axes = fig.subplots(2, 4, sharex=True, sharey=True)
    fig.subplots_adjust(left=.115, right=.905, bottom=.155, top=.774, wspace=.54, hspace=.18)
    # 同一尺度保留大幅变化和零点附近的差别，右侧数字均为未变换的回报差。
    limit = max(1., max(abs(float(r[k])) for r in rows for k in columns))
    ticks = [1, 10 ** int(np.log10(limit))] if limit >= 10 else [1]
    for i, seed in enumerate((11, 12)):
        group = sorted((r for r in rows if int(r["train_seed"]) == seed), key=lambda r: int(r["reset_seed"]))
        resets = [int(r["reset_seed"]) for r in group]
        if resets != list(range(1100, 1108)):
            raise ValueError(f"Expected one paired return per reset for training seed {seed}")
        axes[i, 0].set_ylabel(f"Train seed {seed}", labelpad=17, color=INK, weight="bold", size=12)
        for ax, (key, title) in zip(axes[i], columns.items()):
            _axes(ax)
            if i == 0:
                ax.set_title(title, color=INK, pad=13, size=13, weight="bold")
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xticks([-v for v in reversed(ticks)] + [0] + ticks)
            ax.xaxis.set_major_formatter("{x:g}")
            ax.tick_params(axis="x", labelsize=9)
            ax.tick_params(which="minor", length=0)
            ax.grid(axis="y", color="#EEF3F5", linewidth=.8)
            ax.set(xlim=(-1.5 * limit, 1.5 * limit), ylim=(7.5, -.5))
            ax.set_yticks(range(8), resets)
            ax.axvline(0, color="#879CA6", lw=1.2)
            for y, row in enumerate(group):
                value = float(row[key])
                color = COLORS["B"] if value > 0 else COLORS["U"] if value < 0 else MUTED
                ax.plot(value, y, "o", color=color, zorder=3, ms=7)
                label = f"{value:+.2f}" if abs(value) >= .1 else f"{value:+.2g}"
                ax.text(1.35, y, label, transform=ax.get_yaxis_transform(), color=color,
                        ha="right", va="center", size=10)
    fig.text(.045, .065, "Each row pairs one reset seed. The shared axis is linear within ±1 and logarithmic beyond.",
             size=11, color=MUTED)
    fig.text(.045, .023, f"Pendulum-v1    /    Development    /    {root.name}", size=10, color=MUTED)
    (root / "figures").mkdir(exist_ok=True)
    fig.savefig(root / "figures" / "paired.png")
