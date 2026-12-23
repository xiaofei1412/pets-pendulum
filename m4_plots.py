"""从 M4 的全回合配对表和分组表重画闭环结果，不加载模型或轨迹。"""

import csv

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from plots import COLORS, INK, MUTED, _axes


MARKERS = {'fewer': 'v', 'same': 'o', 'more': '^'}


def signed(value):
    if value == 0:
        return '0'
    return f'{value:+.2f}' if abs(value) >= .1 else f'{value:+.2g}'


def color(value):
    return COLORS['B'] if value > 0 else COLORS['U'] if value < 0 else MUTED


def matrix(rows, stream, gain, contrast):
    pairs = sorted((r for r in rows if (r['stream'], float(r['gain']), r['contrast']) == (stream, gain, contrast)),
                   key=lambda r: (int(r['train_seed']), int(r['reset_seed'])))
    keys = [(int(r['train_seed']), int(r['planner_seed']), int(r['reset_seed'])) for r in pairs]
    trains = [101, 102, 103, 104, 105]
    planners = trains if stream == 'main' else trains[1:] + trains[:1]
    if keys != [(s, p, t) for s, p in zip(trains, planners) for t in range(3100, 3108)]:
        raise ValueError(f'Invalid pair keys for {stream} {gain} {contrast}')
    return pairs, np.array([float(r['delta']) for r in pairs]).reshape(5, 8)


def paired(rows):
    fig = Figure(figsize=(16, 10), dpi=155)
    FigureCanvasAgg(fig)
    fig.text(.05, .94, 'Command return at 80% actuator gain', color=INK, size=21, weight='bold')
    fig.text(.05, .89, 'R (residual trigger) − B (baseline) over 200 steps. Positive values favor R. '
             'Symbols compare bottom crossings under R with B.', size=12, color=MUTED)
    axes = fig.subplots(2, 5, sharex=True, sharey=True)
    fig.subplots_adjust(left=.088, right=.929, bottom=.135, top=.737, wspace=.58, hspace=.85)
    streams = [matrix(rows, stream, .8, 'R-B') for stream in ('main', 'second')]
    limit = max(1., *(abs(x).max() for _, x in streams))
    ticks = [1, 100] if limit >= 100 else [1, 10] if limit >= 10 else [1]
    for i, (pairs, delta) in enumerate(streams):
        label = 'Primary stream' if i == 0 else 'Second stream · sensitivity'
        y = .83 - i * .391
        fig.text(.05, y, label, color=INK, weight='bold', size=14)
        fig.text(.30, y, f'Mean {signed(delta.mean(1).mean())}     Median {signed(np.median(delta))}',
                 size=12, color=INK)
        for j, (kind, symbol) in enumerate(zip(MARKERS, '▼●▲')):
            values = [float(r['delta']) for r in pairs if r['bottom_class'] == kind]
            fig.text(.536 + j * .148, y, f'{symbol}  {kind}  {len(values)}    Σ {signed(sum(values))}',
                     size=10.5, color=MUTED)
        for j, (ax, values) in enumerate(zip(axes[i], delta)):
            group = pairs[j * 8:j * 8 + 8]
            _axes(ax)
            ax.set_xscale('symlog', linthresh=1)
            ax.set_xticks([-x for x in reversed(ticks)] + [0] + ticks)
            ax.xaxis.set_major_formatter('{x:g}')
            ax.tick_params(labelbottom=True)
            ax.tick_params(which='minor', length=0)
            ax.set(xlim=(-1.5 * limit, 1.5 * limit), ylim=(7.5, -.5))
            ax.set_yticks(range(8), [r['reset_seed'] for r in group])
            ax.grid(axis='y', color='#EEF3F5')
            ax.axvline(0, color='#879CA6', lw=1)
            if j == 0:
                ax.set_ylabel('Reset seed', color=MUTED, labelpad=11)
            title = f"Model {group[0]['train_seed']}   /   Planner {group[0]['planner_seed']}"
            ax.set_title(title, color=INK, size=11.5, weight='bold', pad=24)
            signs = f'{sum(values > 0)} / {sum(values == 0)} / {sum(values < 0)}'
            ax.text(0, 1.04, f'Mean {signed(values.mean())}     {signs}', transform=ax.transAxes, color=MUTED)
            for k, (row, v) in enumerate(zip(group, values)):
                ax.plot(v, k, marker=MARKERS[row['bottom_class']], color=color(v), ms=7, zorder=3)
                ax.text(1.40, k, signed(v), transform=ax.get_yaxis_transform(), color=color(v),
                        ha='right', va='center', size=10)
    fig.text(.05, .058, 'Counts beside each model mean show positive / zero / negative pairs. '
             'Σ sums return differences within each crossing category.', color=MUTED, size=11)
    fig.text(.05, .024, 'The shared return axis is linear within ±1 and logarithmic beyond. '
             'Both streams use the same five trained models and eight reset seeds.', color=MUTED, size=11)
    return fig


def control(groups, rows):
    fig = Figure(figsize=(14, 8.6), dpi=155)
    FigureCanvasAgg(fig)
    fig.text(.05, .93, 'Control outcomes across actuator gains', color=INK, size=20, weight='bold')
    fig.text(.05, .88, 'Primary stream only    /    5 trained models × 8 reset seeds    /    '
             '200 steps per episode    /    Positive return differences favor the listed method.', color=MUTED, size=11)
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=.20, right=.91, top=.78, bottom=.18, wspace=.5)
    labels = ['B   Baseline', 'D   Disagreement', 'R   Residual', 'A   Always fit', 'K   Known gain']
    lookup = {(float(r['gain']), r['method']): r for r in groups}
    lookup[1., 'K'] = lookup[1., 'B']
    for i, gain in enumerate((1., .8, .6)):
        for j, method in enumerate('BDRAK'):
            r = lookup[gain, method]
            y = 6 * i + j
            if method != 'B':
                _, x = matrix(rows, 'main', gain, method + '-B')
                delta = x.mean(1).mean()
                axes[0].barh(y, delta, color=color(delta), height=.5)
                axes[0].text(1.06, y, signed(delta), transform=axes[0].get_yaxis_transform(),
                             va='center', color=color(delta))
            if method in 'DRA':
                rate = float(r['eligible_trigger_rate'])
                axes[1].barh(y, rate, color='#6255A5', height=.5)
                axes[1].text(1.06, y, f'{rate:.2%}', va='center', color=INK)
            count = int(r['successes'])
            axes[2].barh(y, count, color='#336681', height=.5)
            axes[2].text(42, y, f"{count} / {r['episodes']}", va='center', color=INK)
        axes[0].text(-.81, 6 * i + 2, f'{gain:.0%}', transform=axes[0].get_yaxis_transform(),
                     color=INK, weight='bold', size=13, va='center')
    for ax, title in zip(axes, ('Mean return vs. B', 'Trigger rate when eligible', 'Episodes with a 20-step hold')):
        _axes(ax)
        ax.set_title(title, loc='left', color=INK, weight='bold', pad=13)
        ax.set_ylim(16.65, -.65)
    axes[0].set_yticks([6 * i + j for i in range(3) for j in range(5)], labels * 3)
    axes[0].set_xscale('symlog', linthresh=1)
    axes[0].xaxis.set_major_formatter('{x:g}')
    axes[0].axvline(0, color=MUTED, lw=1)
    axes[1].set(xticks=[0, .5, 1], xticklabels=['0%', '50%', '100%'], xlim=(0, 1))
    axes[2].set(xticks=[0, 10, 20, 30, 40], xlim=(0, 40))
    fig.text(.05, .085, 'Return axis is linear within ±1 and logarithmic beyond. Each trigger on an eligible '
             'window starts a fit, even when the estimated gain is 1.', color=MUTED)
    fig.text(.05, .043, 'A hold requires |θ| ≤ 15° and |ω| ≤ 1 rad/s for 20 consecutive steps. '
             'K reuses B at 100% gain. F reuses A at 80% gain. The 60% condition is a stress test.', color=MUTED)
    return fig


def plot(root):
    """只读完整 200 步汇总行，按规划流分开绘制。"""
    with (root / 'paired.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['period'] == 'all']
    with (root / 'groups.csv').open(encoding='utf-8-sig', newline='') as f:
        groups = [r for r in csv.DictReader(f)
                  if r['period'] == 'all' and r['train_seed'] == 'all' and r['stream'] == 'main']
    out = root / 'figures'
    out.mkdir(exist_ok=True)
    paired(rows).savefig(out / 'paired.png')
    control(groups, rows).savefig(out / 'control.png')
