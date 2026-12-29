"""Fig. S9 (figS9.pdf). Translate both torus views by four columns without changing site order or ZZ grouping.

    python3 figS9.py [--out DIR]      # writes DIR/figS9.pdf and .png (default: this folder)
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
sys.path[:0]=[str(here),str(here.parent)]
import paper_style  # noqa: E402
import snake_layers  # noqa: E402
snake = vars(snake_layers)
paper_style.apply()
plt.rcParams.update({'font.size':9.2,'axes.labelsize':9.2,'xtick.labelsize':9.2,'ytick.labelsize':9.2,
                     'xtick.top':False,'ytick.right':False,'axes.linewidth':.65})
from matplotlib.legend_handler import HandlerTuple
from collections import defaultdict
from matplotlib.collections import LineCollection


def save(fig,name):
    with plt.rc_context({'savefig.bbox':None}):
        fig.savefig(a.out/(name+'.pdf'))
        fig.savefig(a.out/(name+'.png'),dpi=175)
    plt.close(fig)

order,groups,shape,pbc=snake['groups_torus']()
def shift(q):return ((q[0]+4)%8,q[1])
path=list(map(shift,order))
layers={frozenset((shift(u),shift(v))):k for k,g in enumerate(groups,1) for u,v,_ in g['gates']}
assert len(layers)==112 and len(groups)==8
assert [snake['max_lines'](order,g['gates']) for g in groups]==[2]*8
W,H=330,150
fig=plt.figure(figsize=(W/72,H/72))
pitch=16.3
colors=['#0670AD','#C76B29','#098568','#80529B','#B58113','#48649A','#B5446B','#427B83']
ink='#103C56'
def axis(x0,title):
    ax=fig.add_axes([x0/W,29/H,7*pitch/W,6*pitch/H])
    ax.set_axis_off()
    ax.set_xlim(0,7)
    ax.set_ylim(0,6)
    fig.text((x0+pitch*3.5)/W,6.8/H,title,ha='center',va='center',fontsize=9.2)
    return ax

ax=axis(23,'MPS order')
blue='#126999'
for (x,y),(u,v) in zip(path,path[1:]):
    if abs(x-u)>1:
        for x1,x2 in [(7,7.82),(-.98,0)]:
            ax.plot([x1,x2],[y,y],color=blue,lw=1.12,clip_on=False)
            ax.scatter([x2 if x1==7 else -.66],[y],marker='>',color=blue,s=19,lw=0,clip_on=False)
    else:
        ax.plot([x,u],[y,v],color=blue,lw=1.12,clip_on=False)
        if u!=x or min(y,v)==2:
            ax.scatter([(x+u)/2],[(y+v)/2],s=19,marker='>' if u!=x else ('^' if v>y else 'v'),lw=0,color=blue,clip_on=False)
ax.scatter(*zip(*path),s=7.4,color=ink,zorder=3,clip_on=False)
for idx in [1,28,29,56]:
    ax.text(*path[idx-1],str(idx),ha='center',va='center',fontsize=8.88,color='white',zorder=5,
        bbox=dict(boxstyle='round,pad=.09',facecolor=ink,edgecolor='none'))
ax=axis(193,r'$ZZ$ gates by MPO layer')
def key(x,y,h):return frozenset(((x,y),((x+int(h))%8,(y+int(not h))%7)))
def label(x,y,k):
    ax.text(x,y,str(k),c=colors[k-1],weight='bold',ha='center',va='center',fontsize=9.2,
            bbox=dict(boxstyle='round,pad=.03',fc='white',ec='none'),zorder=5)
seen=set()
for h in (True,False):
    for x,y in path:
        edge=key(x,y,h)
        assert edge not in seen
        seen.add(edge)
        k=layers[edge]
        def pos(t):return (x+t,y) if h else (x,y+t)
        if (x==7 if h else y==6):
            other=(0,y) if h else (x,0)
            segs=[(pos(0),pos(.43)),(other,(-.43,y) if h else (x,-.43))]
        else:segs=[(pos(0),pos(1))]
        ax.add_collection(LineCollection(segs,colors=colors[k-1],linewidths=[1.85,1.68,1.68,1.55,1.48,1.23,1.36,1.03][k-1],clip_on=False,capstyle='butt'))
for y in range(7):
    assert len(set(layers[key(x,y,True)] for x in range(8) if x!=3))==1
    for x in [1.5,5.5]:
        label(x,y,layers[key(7,y,True)])
for x in range(8):
    label(x,6.91,layers[key(x,6,False)])
    if x not in [3,4]:
        assert all(layers[key(x,y,False)]==8 for y in range(7))
        label(x,2.5,8)
    else:
        assert [layers[key(x,y,False)] for y in range(7)]==[1,2,2,3,3,5,4]
        label(x,5.5,5)
for y in [0,2,4,6]:
    label(3.5,y+.5 if y<6 else y,layers[key(3,y,True)])
assert seen==set(layers)
ax.scatter(*zip(*path),s=6.1,color='#163343',linewidths=0,clip_on=False,zorder=3)
save(fig,'figS9')
