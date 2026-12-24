"""Recompute PETS tables and figures from the public CSVs. No training or GPU required."""
import csv
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / "results"
SEEDS = range(101, 106)
INK, SUB, TEAL, RUST, GRID = "#132C43", "#4C6275", "#067B73", "#BD531F", "#DCE5E9"


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def vector(rows, field="return_cmd"):
    return np.array([float(r[field]) for r in rows])


def select(rows, **filters):
    return [r for r in rows if all(r[k] == str(v) for k, v in filters.items())]


def grid(rows, field="return_cmd", *, variable=False, n=8):
    # 按显式的训练种子、初态和开局配对，不依赖 CSV 排列。每个键只能有一个回合。
    base = 4100 if variable else 3100
    starts = ("normal", "weak") if variable else ("",)
    keys = list(product(SEEDS, range(base, base + n), starts))
    d = {(int(r["train_seed"]), int(r["reset_seed"]), r["start"]): float(r[field]) for r in rows}
    if len(rows) != len(d) or d.keys() != set(keys):
        raise ValueError(f"Missing, duplicate or unexpected entries for {field}")
    shape = (5, n, 2) if variable else (5, n)
    return np.array([d[k] for k in keys]).reshape(shape)


def stats(label, x):
    # 行是独立训练，列是共用的初态。留一初态时同时去掉所有模型的同一列。
    omit = [(x.sum() - column.sum()) / (x.size - len(column)) for column in x.T]
    print(f"{label:22}  mean {x.mean(1).mean():+9.4f}  median {np.median(x):+8.4f}"
          f"  positive {np.sum(x > 0):2d}/{x.size}  omit one reset [{min(omit):+.4f}, {max(omit):+.4f}]")


def page(title, sub, two=False):
    fig, axes = plt.subplots(1, 2 if two else 1, figsize=(11.4, 5.25))
    fig.subplots_adjust(left=.096, right=.96, bottom=.23, top=.76, wspace=.28)
    fig.text(.057, .892, title, fontsize=18, weight="bold", color=INK)
    fig.text(.058, .818, sub, color=SUB, fontsize=11)
    for ax in np.atleast_1d(axes):
        ax.tick_params(length=0, pad=7, colors=SUB)
        ax.set_axisbelow(True)
        for edge in ax.spines.values():
            edge.set_visible(False)
    return fig, axes


def save(fig, name, note):
    fig.text(.058, .05, note, color=SUB, fontsize=10.3)
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=160, facecolor="white")
    plt.close(fig)


def learning(episodes):
    # 最后一个快照也只用与早期相同的四个初态，另外四个初态只进最终评估。
    steps = [200, 600, 1000, 2000]
    learning_rows = [r for r in select(episodes, stage="M3", method="B", gain=1.0)
                     if r["phase"] in ("early", "eval") and 3100 <= int(r["reset_seed"]) <= 3103]
    groups = [select(learning_rows, checkpoint_step=t) for t in steps]
    values = np.stack([grid(g, n=4).mean(1) for g in groups])
    mean = values.mean(1)
    counts = [int(vector(g, "success").sum()) for g in groups]
    print("Training steps", steps, "mean evaluation return", mean.round(3), "holds out of 20", counts)
    fig, ax = page("How quickly does PETS learn to balance the pendulum?",
                   "Normal torque   /   5 trained ensembles, each tested from the same 4 starting states")
    ax.grid(axis="y", color=GRID)
    ax.plot(steps, values, lw=1.5, marker="o", markersize=4, color="#A4B8C5")
    ax.plot(steps, mean, lw=3, marker="o", markersize=8, color=TEAL)
    for x, y in zip(steps, mean):
        ax.annotate(f"{y:.1f}", (x, y), xytext=(0, 11), textcoords="offset points",
                    ha="center", color=TEAL, fontsize=11, weight="bold", backgroundcolor="white")
    ax.set(xticks=steps, ylim=(-1650, 150), yticks=[-1600, -1200, -800, -400, 0],
           xlabel="Training steps", ylabel="Return over 200 steps")
    save(fig, "learning", "Gray lines show each ensemble. The green line shows their mean. Higher returns are better.")


def diagnostics():
    table = read("diagnostics.csv")
    fractions = []
    for gain in (1.0, .8, .6):
        rows = select(table, gain=gain)
        low, joint, total = [int(vector(rows, k).sum()) for k in ("low", "low_large", "steps")]
        fractions.append(joint / total)
        print(f"Torque {gain:.0%}  low spread & high error {joint}/{total}  conditional {joint}/{low}"
              f"  R false alarms {int(vector(rows, 'R_fp').sum())}/{int((vector(rows, 'R_fp') + vector(rows, 'R_tn')).sum())}"
              f"  MAE {vector(rows, 'mae_B').mean():.6f} -> {vector(rows, 'mae_fit').mean():.6f}"
              f"  AP (D/R/C)", [round(float(vector(rows, f'{s}_average_precision').mean()), 5) for s in "DRC"])
    example = read("example.csv")
    q, = select(table, train_seed=101, gain=.8)
    d = vector(example, "d") / float(q["threshold_spread"])
    e = vector(example, "e") / float(q["threshold_error"])
    joint = (d <= 1) & (e > 1)
    fig, (left, right) = page("Five ensemble members can agree and still be wrong",
        "One episode at 80% torque (left)   /   Low spread and high error across all 40 episodes per condition (right)", True)
    left.set_xscale("log")
    left.scatter(d, e, c=np.where(joint, RUST, "#809CA9"), s=20, alpha=.84, edgecolors="none")
    left.axvline(1, color=INK, ls="--", lw=1)
    left.axhline(1, color=INK, ls="--", lw=1)
    left.set(xlabel="Spread / normal median (log scale)", ylabel="Error / normal 95th percentile",
             xticks=[.5, 1, 2, 5, 10, 20, 40], xticklabels=["0.5", "1", "2", "5", "10", "20", "40"])
    left.minorticks_off()
    left.text(.33, .94, f"{joint.sum()} / {len(e)} highlighted", transform=left.transAxes, color=RUST, va="top")
    right.barh([2, 1, 0], fractions, height=.43, color=[INK, RUST, RUST])
    for y, f in zip([2, 1, 0], fractions):
        right.text(f + .01, y, f"{f:.2%}", va="center", color=INK, weight="bold")
    right.grid(axis="x", color=GRID)
    right.set(yticks=[2, 1, 0], yticklabels=["100%", "80%", "60%"], xlim=(0, .58), xlabel="Share of steps",
              xticks=np.arange(6)/10, xticklabels=[f"{i}%" for i in range(0, 60, 10)])
    save(fig, "diagnostics", "Left   Model 101, reset 3100. Dashed lines mark calibration thresholds.     Right   8,000 steps per torque level.")


def control(episodes):
    fixed = select(episodes, phase="eval", order="")
    for gain in (1.0, .8, .6):
        methods = {}
        for key in ("UBADR" if gain == 1 else "BADRK"):
            rows = select(fixed, stream="main", gain=gain, method=key)
            methods[key] = grid(rows)
            print(f"Torque {gain:.0%}  {key}  mean {methods[key].mean():9.3f}"
                  f"  held {int(vector(rows, 'success').sum())}/40"
                  f"  stable for final 50 steps {sum(vector(rows, 'stable_last50') == 1)}/40")
        print("  R-B / R-A / R-D", [round(float((methods["R"] - methods[k]).mean()), 6) for k in "BAD"])
        residual = select(fixed, stream="main", gain=gain, method="R")
        print("  R identical to A", int(vector(residual, "identical_to_A").sum()),
              "of 40 | R fits", int(vector(residual, "estimated").sum()))
    fig, ax = page("A few swing-ups account for most of the gain",
                   "80% torque   /   Each dot compares residual-triggered correction (R) with unmodified PETS (B).")
    fig.subplots_adjust(top=.69)
    ax.axvline(0, color=INK, lw=1)
    ax.grid(axis="x", color=GRID)
    for stream, shift, color, name in [("main", .14, TEAL, "Main"), ("second", -.14, RUST, "Second")]:
        rows = select(fixed, gain=.8, stream=stream)
        x = grid(select(rows, method="R")) - grid(select(rows, method="B"))
        stats(f"80% R-B {stream}", x)
        print(f"  {stream} seed means", x.mean(1).round(4), f"largest pair {x.max()/x.sum():.2%} of net change")
        y = np.arange(4, -1, -1)[:, None] + shift + np.linspace(-.065, .065, 8)
        ax.scatter(x, y, color=color, s=32, alpha=.82, marker="o" if stream == "main" else "D",
                   label=f"{name} stream   mean {x.mean():+.2f}   median {np.median(x):+.2f}")
        a, b = np.unravel_index(x.argmax(), x.shape)
        ax.annotate(f"{x.max():+.2f}", (x[a, b], y[a, b]), xytext=(-9, -3),
                    textcoords="offset points", color=color, ha="right", weight="bold")
    ticks = [-.1, 0, .1, .2, .5, 1, 3, 10, 30, 100]
    ax.set_xscale("symlog", linthresh=.2)
    ax.set(yticks=range(5), yticklabels=list(SEEDS)[::-1], ylabel="Training seed", xlim=(-.2, 175),
           xticks=ticks, xticklabels=[str(x) for x in ticks], xlabel="Paired return difference   R − B")
    ax.minorticks_off()
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(.5, 1.01), frameon=False, labelcolor=INK, fontsize=10.5)
    save(fig, "control", "The scale is linear within ±0.2 and logarithmic beyond it. Both planning streams use the same five trained ensembles.")


def history(episodes):
    pred = read("predictions.csv")
    def grid5(group, field="return_cmd"):
        return grid(group, field, variable=True)

    delta, counts = [], []
    contribution = 0.
    for order, sign in [("block", 1), ("mix", -1)]:
        run = select(episodes, stage="M5-E1", order=order)
        a, m = select(run, method="A"), select(run, method="M")
        x = grid5(a) - grid5(m)
        changed = grid5(a, "bottom_count") != grid5(m, "bottom_count")
        contribution += sign * x[changed].sum() / x.size
        delta.append(x)
        stats(f"{order} A-M", x.mean(-1))
        print("  J (B/M/A/R)", [round(float(grid5(select(run, method=k)).mean()), 4) for k in "BMAR"],
              "A-M by start (normal/weak)", x.mean((0, 1)).round(4), "crossing count changed", changed.sum())
        # 误差来自同一组 B 的实际观测和命令，控制回报来自 A/M 分别接管的轨迹。
        group = select(pred, order=order)
        lower = grid5(group, "mae_A") < grid5(group, "mae_M")
        counts.append((lower.sum(), (x > 0).sum()))
        residual = select(run, method="R")
        print("  A wins on forecast / return", int(lower.sum()), int((x > 0).sum()), "of 80")
        print("  R identical to A", int(vector(residual, "identical_to_A").sum()),
              "of 80 | R fits", int(vector(residual, "estimated").sum()))
        for method in "AM":
            print(f"  {method} mean absolute error {vector(group, 'mae_'+method).mean():.6f}"
                  f"  RMSE {np.sqrt(vector(group, 'mse_'+method).mean()):.6f} rad/s")
    t = delta[0] - delta[1]
    stats("T (block minus mix)", t.mean(-1))
    print("  T by start (normal/weak)", t.mean((0, 1)).round(4),
          f"share from changed crossing counts {contribution/t.mean():.2%}")
    fig, (left, right) = page("Better forecasts do not guarantee better control",
        "Exploratory test   /   Rolling estimate (A) versus a fixed 80% estimate (M)   /   80 pairs per schedule", True)
    left.axvline(0, color=INK, lw=1)
    left.grid(axis="x", color=GRID)
    right.grid(axis="x", color=GRID)
    for j, (name, color) in enumerate([("50-step blocks", TEAL), ("Shuffled", RUST)]):
        left.scatter(delta[j].mean((1, 2)), np.arange(4, -1, -1) + (.09 if j == 0 else -.09), s=48, color=color,
                     marker="o" if j == 0 else "D", label=name)
        y = np.array([1, 0]) + (.17 if j == 0 else -.17)
        right.barh(y, counts[j], height=.26, color=color)
        for h, v in zip(y, counts[j]):
            right.text(v + 2, h, f"{v}", va="center", color=INK, weight="bold")
    left.set(yticks=range(5), yticklabels=list(SEEDS)[::-1], ylabel="Training seed",
             xlim=(-10, 10), xlabel="Mean return difference   A − M")
    right.set(yticks=[1, 0], yticklabels=["Lower\nerror", "Higher\nreturn"], xticks=range(0, 81, 20),
              ylim=(-.55, 1.55), xlim=(0, 90), xlabel="Pairs favoring A (out of 80)")
    fig.legend(*left.get_legend_handles_labels(), ncol=2, loc="upper right",
               bbox_to_anchor=(.96, .944), frameon=False, labelcolor=INK)
    save(fig, "history", "Error uses identical commands from B. Return compares independent closed-loop trajectories from the same reset.")


if __name__ == "__main__":
    episodes = read("episodes.csv")
    for stage, count in [("M3", 320), ("M4", 520), ("M5-E1", 640)]:
        batch = select(episodes, stage=stage)
        if len(batch) != count or any(r["steps"] != "200" for r in batch):
            raise ValueError(f"Unexpected episode count or duration for {stage}")
    (ROOT / "figures").mkdir(exist_ok=True)
    learning(episodes)
    diagnostics()
    control(episodes)
    history(episodes)
