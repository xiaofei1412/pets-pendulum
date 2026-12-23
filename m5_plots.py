"""M5-E1 逐模型配对和实际采用增益。图只消费完整轨迹和离线回报表。"""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from formal import rows
from plots import INK, MUTED, _axes


TEAL, RUST, VIOLET = '#00786C', '#C35120', '#6650A4'


def pair_plot(path, values):
    fig = Figure(figsize=(14, 6.5), dpi=155)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3, sharey=True, sharex=True)
    fig.subplots_adjust(left=.085, right=.965, top=.74, bottom=.22, wspace=.18)
    fig.text(.06, .90, 'Tracking the actuator vs. using its mean gain', color=INK, weight='bold', size=20)
    fig.text(.06, .837, 'Each dot averages both starts for one reset. Diamonds show the training-seed mean. '
             'Positive A − M favors tracking.', color=MUTED, size=11)
    seeds = sorted({int(r['train_seed']) for r in values})
    data = sorted(values, key=lambda r:(int(r['train_seed']),int(r['reset_seed'])))
    arrays = [np.array([(float(r[k+'_normal'])+float(r[k+'_weak']))/2 for r in data]).reshape(len(seeds),-1)
              for k in ('block','mix')]
    arrays.append(arrays[0]-arrays[1])
    limit = max(1.,np.max(np.abs(arrays)))*1.25
    for ax, x, title in zip(axes, arrays, ('Block    A − M','Shuffle    A − M','Difference    Block − shuffle')):
        _axes(ax)
        ax.set_xscale('symlog', linthresh=1)
        ax.set_xlim(-limit,limit)
        ax.axvline(0,color=MUTED,lw=1)
        ax.set_yticks(np.arange(len(seeds)),seeds)
        ax.set_ylim(len(seeds)-.5,-.5)
        for i, v in enumerate(x):
            ax.scatter(v,i+np.linspace(-.29,.29,len(v)),c=np.where(v>0,TEAL,RUST),s=24,zorder=3)
            ax.scatter(v.mean(),i,s=75,marker='D',color=INK,edgecolor='white',zorder=4)
        ax.set_title(title+'\n'+f'Mean {x.mean():+.3f}',size=12,pad=10,color=INK)
        ax.xaxis.set_major_formatter('{x:g}')
        ax.set_xlabel('Command return difference',labelpad=10,color=MUTED)
    fig.text(.06,.066,'Exploratory    /    Resets ordered top to bottom within each row    /    '
             'Linear within ±1, logarithmic outside    /    5 trained models',color=MUTED)
    fig.savefig(path)


def trace_plot(path, traces, pair, title):
    s, r = int(pair['train_seed']),int(pair['reset_seed'])
    order, start = pair['order'],pair['start']
    fig = Figure(figsize=(13,7.6),dpi=155)
    FigureCanvasAgg(fig)
    axes = fig.subplots(3,1,sharex=True)
    fig.subplots_adjust(left=.118,right=.805,top=.82,bottom=.145,hspace=.28)
    fig.text(.06,.924,title,color=INK,weight='bold',size=19)
    fig.text(.06,.87,f"Model {s}    /    Reset {r}    /    {order}, {start} start    /    "
             f"Full return A − M  {float(pair['delta']):+.4f}",color=MUTED,size=12)
    g = traces[s,r,order,start,'B']['gain']
    axes[0].step(np.arange(200),g,where='post',lw=3,color=INK,label='True gain',alpha=.7)
    for m,color in [('B','#758597'),('M',VIOLET),('A',TEAL),('R',RUST)]:
        z = traces[s,r,order,start,m]
        style = '--' if m=='R' else '-'
        if m!='B':
            axes[0].step(np.arange(200),z['model_gain'],where='post',color=color,lw=1.6,ls=style,label=m)
        theta = np.arctan2(z['next_obs'][:,1],z['next_obs'][:,0])
        axes[1].plot(abs(np.degrees(theta)),color=color,lw=1.5,ls=style,label=m)
        axes[2].plot(z['reward_cmd'].cumsum(),color=color,ls=style,lw=1.7,
                     label=f"{m}    {z['reward_cmd'].sum():.2f}")
    for ax, label in zip(axes, ('Gain','Upright error\n(deg)','Cumulative\nreturn')):
        _axes(ax)
        ax.set_xlim(0,199)
        ax.set_ylabel(label,rotation=0,ha='center',va='center',color=INK)
        ax.yaxis.set_label_coords(-.10,.5)
        ax.legend(frameon=False,loc='center left',bbox_to_anchor=(1.015,.5))
        if order=='block':
            for t in (50,100,150):
                ax.axvline(t,color=MUTED,ls=':',lw=1)
    axes[0].set_ylim(.45,1.07)
    axes[2].set_xlabel('Decision t',labelpad=8)
    fig.text(.06,.042,'Gain is chosen before execution. Angle is measured afterward. Dashed R overlaps A when their decisions agree.',color=MUTED)
    fig.savefig(path)


def plot(root, traces):
    out = root/'figures'
    out.mkdir()
    pair_plot(out/'paired.png',[r for r in rows(root/'t_components.csv') if r['period']=='all'])
    pairs = [r for r in rows(root/'paired.csv') if r['period']=='all' and r['contrast']=='A-M']
    case, = [r for r in pairs if (r['train_seed'],r['reset_seed'],r['order'],r['start'])
             == ('101','4100','block','normal')]
    trace_plot(out/'block.png',traces,case,'Prespecified case    /    50-step blocks')
    trace_plot(out/'minimum.png',traces,min(pairs,key=lambda r:float(r['delta'])),
               'Smallest A − M across both schedules    /    Selected after replay')
