"""Fig. S5 of the paper (figs/figS5.pdf): (a) energy matching of the thermal
PEPO, (b) PEPO with ordinary and thermal BP against ASOC on 11x11.

Reads energy_vs_beta.csv (panel a, D_rho = 4, 8, 12) and xc_11x11.csv (panel b: PEPO
identity/thermal D = 24, 32, 48 by SRC + RTM, ASOC chi = 1024 final cut) from this folder.
    python3 figS5.py [--out DIR]      # writes DIR/figS5.pdf (default: this folder)
"""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

parser = argparse.ArgumentParser()
here = Path(__file__).resolve().parent
parser.add_argument('--out', type=Path, default=here)
a = parser.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0,str(here.parent))   # paper_style
import paper_style  # noqa: E402
paper_style.apply()
W,H=504,166
# Use the Fig. S2 type sizes at the same printed width.
scale = W / (72 * paper_style.PAGEW)
axis_pt, tick_pt, key_pt = (pt * scale for pt in (9, 8.5, 7.6))
plt.rcParams.update({'font.size':axis_pt,'axes.labelsize':axis_pt,
                     'xtick.labelsize':tick_pt,'ytick.labelsize':tick_pt,
                     'xtick.top':False,'ytick.right':False,'axes.linewidth':.65})
from matplotlib.legend_handler import HandlerTuple
from collections import defaultdict
from matplotlib.collections import LineCollection


def save(fig,name):
    with plt.rc_context({'savefig.bbox':None}):
        fig.savefig(a.out/(name+'.pdf'))
    plt.close(fig)

fig=plt.figure(figsize=(W/72,H/72))
left,right=[fig.add_axes([x/W,28/H,210/W,119/H]) for x in (29,286)]
for ax, panel in zip((left, right), 'ab'):
    ax.text(0, 1.085, f'({panel})', transform=ax.transAxes,
            ha='left', va='center', fontsize=axis_pt)
    ax.tick_params(length=2.6,width=.65,pad=2,labelsize=tick_pt)
    ax.grid(False)
    ax.xaxis.labelpad=1.5
    ax.yaxis.labelpad=1.5
def legend(ax,handles,labels):
    ax.legend(handles,labels,handler_map={tuple:HandlerTuple(ndivide=None,pad=.04)},
              loc='center',bbox_to_anchor=(.5,1.085),ncol=len(labels),frameon=False,
              fontsize=key_pt,handlelength=1.35,handletextpad=.32,columnspacing=.98,
              borderaxespad=0,borderpad=0)

series=defaultdict(list)
with (here/'energy_vs_beta.csv').open() as f:
    for r in csv.DictReader(f):
        assert float(r['dtau'])==.05
        series[int(r['D_rho'])].append((float(r['beta']),float(r['energy'])/121))
colors={4:'#E6820E',8:'#197BB7',12:'#159579'}
markers={4:'o',8:'s',12:'^'}
target=-3.04438
m={}
for D in sorted(series):
    b,e=np.array(sorted(series[D])).T
    assert len(e)==13 and np.all(np.diff(e)<0) and e[-1]<target<e[-2]
    m[D]=np.interp(target,e[::-1],b[::-1])
    left.plot(b,e,ls='-',lw=.88,marker=markers[D],markevery=({4:1,8:2,12:0}[D],3),
              ms=3.75,mew=.4,mfc=colors[D],color=colors[D],label=rf'$D_\rho={D}$',zorder=D)
for line in left.lines:
    line.set_zorder(4)
# Keep staggered marks on top of coinciding curves.
for d,idx in [(4,1),(8,2),(12,0)]:
    b,e=np.array(sorted(series[d])).T
    left.plot(b[idx::3],e[idx::3],ls='none',marker=markers[d],ms=3.75,mew=.4,color=colors[d],zorder=6)
print('matches',m)
left.axhline(target,ls='--',lw=.85,color='.25',label=r'$E_0/N$')
left.set(xlabel=r'$\beta J$',ylabel=r'$E(\beta)/N$',xlim=(0,.61),ylim=(-3.25,.07),
         xticks=[0,.1,.2,.3,.4,.5,.6],yticks=[-3,-2,-1,0])
legend(left,*left.get_legend_handles_labels())
ins=left.inset_axes([.59,.535,.37,.41])
ins.set(xlim=(min(m)-1.2,max(m)+1.2),ylim=(.578,.589),xticks=sorted(m),yticks=[.58,.584,.588],
        xlabel=r'$D_\rho$',ylabel=r'$\beta_{\rm m}J$')
ins.tick_params(length=2,pad=1.6,labelsize=key_pt)
ins.xaxis.label.set_size(tick_pt)
ins.yaxis.label.set_size(tick_pt)
ins.yaxis.labelpad=2
ins.xaxis.labelpad=0
ins.grid(False)
ins.axhline(.58,color='.45',ls='--',lw=.7)
ins.plot(list(m),list(m.values()),'-',lw=.85,c='.5')
for D in m:
    ins.plot(D,m[D],color=colors[D],marker=markers[D],ms=4.2,markeredgewidth=0)
S=defaultdict(list)
# ASOC (snake_mps) rows at the final cut; PEPO rows by SRC + RTM.
with (here/'xc_11x11.csv').open() as f:
    for row in csv.DictReader(f):
        S[row['series'],int(row['D'])].append((float(row['Jt']),float(row['value'])))
handles=[]
for key,cols,symbol in [('identity',['#86CFB7','#36AF91','#00765F'],'o'),
                        ('thermal',['#D6B4E2','#B083CB','#794299'],'s')]:
    lines=[]
    for j,bond in enumerate([24,32,48]):
        t,v=zip(*sorted(S[key,bond]))
        lines+=right.plot(t,v,lw=1.05,marker=symbol,ms=3,mew=0,color=cols[j],markevery=(2 if key=='thermal' else 0,4))
    handles.append(tuple(lines))
t,v=zip(*sorted(S['snake_mps',1024]))
reference,=right.plot(t,v,ls='--',dashes=(3,1.6),lw=1.12,color='#197BB7',zorder=7)
legend(right,[reference],[r'ASOC $\chi=1024$'])
# Direct key for each D_O, using the same points and lines as the traces.
for x,lab in zip([.16,.37,.51,.65],[r'$D_O$','24','32','48']):
    right.text(x,.336,lab,ha='center',va='center',fontsize=key_pt,transform=right.transAxes)
for row,y in enumerate([.214,.096]):
    right.text(.16,y,('BP','Thermal BP')[row],ha='center',va='center',fontsize=key_pt,transform=right.transAxes)
    for x,line in zip([.37,.51,.65],handles[row]):
        right.plot([x-.047,x,x+.047],[y]*3,lw=1.25,color=line.get_color(),marker=line.get_marker(),
                   ms=3.8,markevery=[1],mew=0,transform=right.transAxes)
right.set(xlim=(0,1.5),ylim=(.55,1.015),xticks=[0,.3,.6,.9,1.2,1.5],yticks=[.6,.7,.8,.9,1],
          xlabel='$Jt$',ylabel=r'$\langle X_c\rangle$')
right.text(.965,.94,r'$11\times11$',transform=right.transAxes,ha='right',va='top',fontsize=key_pt)
for ax,xc in [(left,134),(right,391)]:
    text=ax.get_xlabel()
    ax.set_xlabel('')
    fig.text(xc/W,7/H,text,fontsize=axis_pt,va='center',ha='center')
save(fig,'figS5')
